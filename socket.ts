import { DEFAULT_RUNTIME } from "@/config/config.js";
import { TChannels } from "@/interfaces/common.interface.js";
import {
    ConnectedClientDataForWS,
    TaggedSocket,
} from "@/interfaces/websocket.interface.js";
import RagAgentVoiceLangGraphRuntimeService, {
    IVoiceSessionHandle,
} from "@/services/runtime/rag_agent_voice.lang-graph.service.js";
import { logger } from "@/utils/logger.js";

// ═════════════════════════════════════════════════════════════════════════════
// Config
// ═════════════════════════════════════════════════════════════════════════════
const START_TIMEOUT_MS = Number(process.env.VOICE_START_TIMEOUT_MS || 10_000); // no "start" event -> close
const IDLE_HANGUP_SEC = Number(process.env.VOICE_IDLE_HANGUP_SEC || 60); // nobody speaks -> hang up (0 = off)
const MAX_CALL_SEC = Number(process.env.VOICE_MAX_CALL_SEC || 3600); // hard cap per call (0 = off)
const BILLING_PULSE_SEC = Number(process.env.VOICE_BILLING_PULSE_SEC || 30);
const MAX_PENDING_BYTES = 32_000 * 5; // 5s of 16kHz PCM16 buffered while the AI session connects
const MAX_OUT_BUFFER = 1 << 20; // 1MB: caller too slow -> drop audio instead of growing memory

// What your SIP/Asterisk server sends when the "start" event doesn't say.
// Old code used RMS on 16-bit samples -> most likely slin (pcm16) 8kHz. Confirm with the SIP team.
const DEFAULT_FORMAT: AudioFormat = {
    encoding: "pcm16",
    sampleRate: 8000,
    channels: 1,
    outEncoding: "pcm16",
    outSampleRate: 8000,
    outChannels: 1,
};

type CallState = "idle" | "starting" | "live" | "closed";

type EndReason =
    | "caller_hangup"
    | "caller_stop"
    | "socket_error"
    | "start_timeout"
    | "idle_timeout"
    | "max_duration"
    | "model_closed"
    | "session_error";

/** One adapter per WebSocket connection (= one phone call). */
export default class TelephoneVoiceAdapter {
    private readonly clientData: ConnectedClientDataForWS;
    private readonly socketClient: TaggedSocket;
    private readonly exId: string;

    private state: CallState = "idle";
    private agentSession: IVoiceSessionHandle | null = null;
    private pending: Buffer[] | null = [];
    private pendingBytes = 0;

    private codec = new AudioCodec(DEFAULT_FORMAT);
    private gotMedia = false; // format can only change before the first audio frame
    private jsonMode = false; // reply in the same framing the caller uses (binary or JSON media)
    private streamSid: string | null = null;
    private call = {
        callerIdNumber: null as string | null,
        callerIdName: null as string | null,
    };

    private usage = {
        connectedAt: Date.now(),
        answeredAt: 0,
        endedAt: 0,
        userBytes16k: 0,
        aiBytes24k: 0,
    };
    private startTimer: NodeJS.Timeout | null = null;
    private pulseTimer: NodeJS.Timeout | null = null;
    private idleTimer: NodeJS.Timeout | null = null;
    private maxTimer: NodeJS.Timeout | null = null;

    constructor(
        clientData: ConnectedClientDataForWS,
        socketClient: TaggedSocket,
        exId: string,
    ) {
        this.clientData = clientData;
        this.socketClient = socketClient;
        this.exId = exId;
        this.startTimer = setTimeout(
            () => this.close("start_timeout", 1008),
            START_TIMEOUT_MS,
        );
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Inbound (caller -> agent)
    // ─────────────────────────────────────────────────────────────────────────
    public async handler(
        isBinary: boolean,
        rawData: Buffer | string,
    ): Promise<void> {
        if (this.state === "closed") return;

        if (isBinary) {
            this.passToAgent(
                Buffer.isBuffer(rawData) ? rawData : Buffer.from(rawData),
            );
            return;
        }

        let message: any;
        try {
            message = JSON.parse(rawData.toString());
        } catch {
            return;
        }

        // Accept both { event } (Asterisk/Twilio style) and { type }
        switch (message.event ?? message.type) {
            case "start":
                return this.onStart(message);
            case "media":
                if (message.media?.payload) {
                    this.jsonMode = true;
                    this.passToAgent(
                        Buffer.from(message.media.payload, "base64"),
                    );
                }
                return;
            case "stop":
                return this.close("caller_stop");
        }
    }

    private async onStart(message: any): Promise<void> {
        if (this.state !== "idle") return; // ignore duplicate "start" (prevents 2 AI sessions)
        this.state = "starting";
        this.clearTimer("startTimer");

        // Caller info: Asterisk (top level) or Twilio (nested under "start")
        const s = message.start ?? {};
        this.call.callerIdNumber =
            message.callerIdNumber ??
            s.callerIdNumber ??
            s.from ??
            this.clientData.number ??
            null;
        this.call.callerIdName = message.callerIdName ?? s.callerIdName ?? null;
        this.streamSid = message.streamSid ?? s.streamSid ?? null;

        // Optional audio format from the start event
        const mf = s.mediaFormat ?? message.mediaFormat;
        if (mf && !this.gotMedia) {
            const fmt = resolveFormat(mf);
            if (fmt) this.codec = new AudioCodec(fmt);
        }

        logger.info(
            `[voice ${this.exId}] start — caller ${this.call.callerIdName ?? "?"} <${this.call.callerIdNumber ?? "?"}> format ${this.codec.label}`,
        );

        try {
            const session = await this.invokeAgent();

            // Caller hung up while we were connecting -> don't leak the Gemini session
            if (this.state !== "starting") {
                session.close();
                return;
            }

            this.agentSession = session;
            this.state = "live";

            // Call is answered: billing + safety timers start now
            this.usage.answeredAt = Date.now();
            let pulses = 0;
            this.pulseTimer = setInterval(() => {
                pulses++;
                this.sendJson({
                    event: "billing",
                    pulses,
                    seconds: pulses * BILLING_PULSE_SEC,
                });
            }, BILLING_PULSE_SEC * 1000);
            if (MAX_CALL_SEC)
                this.maxTimer = setTimeout(
                    () => this.close("max_duration"),
                    MAX_CALL_SEC * 1000,
                );
            this.resetIdle();

            this.sendJson({ event: "ready", exId: this.exId });

            // Flush audio that arrived while connecting
            for (const buf of this.pending ?? []) {
                this.usage.userBytes16k += buf.length;
                session.sendAudio(buf);
            }
            this.pending = null;
            this.pendingBytes = 0;
        } catch (err: any) {
            logger.error(`[voice ${this.exId}] agent start failed:`, err);
            this.sendJson({
                event: "error",
                message: "Failed to start voice session",
            });
            this.close("session_error", 1011);
        }
    }

    private passToAgent(raw: Buffer): void {
        if (!raw.length || this.state === "closed") return;
        this.gotMedia = true;

        const pcm16k = this.codec.fromCaller(raw); // any format -> PCM16 16kHz mono
        if (!pcm16k.length) return;

        if (this.agentSession) {
            this.usage.userBytes16k += pcm16k.length;
            this.agentSession.sendAudio(pcm16k);
        } else if (
            this.pending &&
            this.pendingBytes + pcm16k.length <= MAX_PENDING_BYTES
        ) {
            this.pending.push(pcm16k);
            this.pendingBytes += pcm16k.length;
        }
        // else: buffer full while connecting -> drop (bounded memory under load)
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Outbound (agent -> caller). Arrow function: keeps `this` when passed as a callback.
    // ─────────────────────────────────────────────────────────────────────────
    private passToUser = (payload: {
        type: string;
        [key: string]: any;
    }): void => {
        if (this.state === "closed") return;

        switch (payload.type) {
            case "audio": {
                const pcm24k = payload.data as Buffer;
                this.usage.aiBytes24k += pcm24k.length;
                this.resetIdle();
                this.sendAudio(this.codec.toCaller(pcm24k)); // PCM16 24kHz -> caller format
                return;
            }
            case "interrupted":
                this.codec.resetOut();
                this.sendJson({ event: "clear" }); // caller must flush its playback buffer
                return;
            case "closed":
                this.close("model_closed", 1011);
                return;
            case "userText":
            case "aiText":
                this.resetIdle();
                break;
        }

        const { type, ...rest } = payload;
        this.sendJson({ event: type, ...rest });
    };

    private sendAudio(audio: Buffer): void {
        if (!audio.length || this.socketClient.readyState !== 1) return;
        if (this.socketClient.bufferedAmount > MAX_OUT_BUFFER) return; // backpressure: drop, don't queue
        if (this.jsonMode)
            this.sendJson({
                event: "media",
                media: { payload: audio.toString("base64") },
            });
        else this.socketClient.send(audio, { binary: true });
    }

    private sendJson(obj: Record<string, any>): void {
        if (this.socketClient.readyState !== 1) return;
        if (this.streamSid) obj.streamSid = this.streamSid;
        this.socketClient.send(JSON.stringify(obj));
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Agent
    // ─────────────────────────────────────────────────────────────────────────
    private async invokeAgent(): Promise<IVoiceSessionHandle> {
        const userId = this.call.callerIdNumber ?? this.clientData.userId;
        const userData = {
            id: userId,
            channel: {
                name: this.clientData.channel,
                id: this.call.callerIdNumber ?? this.clientData.number,
                integrationId: "",
            },
            email: "",
            extras: {},
            name: this.call.callerIdName ?? "",
        };
        const params = {
            channel: this.clientData.channel as TChannels,
            exId: this.exId,
            user: { id: userData.id, data: userData },
            agentName: this.clientData.agentName,
            cuId: this.clientData.consumerUnitId,
            integrationConfig: {},
            version: this.clientData.version,
            agentConfig: {},
            runtime: DEFAULT_RUNTIME,
            orgId: this.clientData.orgId,
            agentId: this.clientData.agentId,
            isDefaultWorkflow: true,
            agentType: this.clientData.agentType,
        };

        const mainAgent = new RagAgentVoiceLangGraphRuntimeService(
            params,
            this.passToUser,
        );

        // Opening instruction -> the AI speaks first
        const opening = this.call.callerIdName
            ? `(Call connected. The caller's name is ${this.call.callerIdName}. Greet them briefly.)`
            : "";
        const result = await mainAgent.run(opening);

        if (
            result.status !== "SUCCESS" ||
            typeof (result.data as IVoiceSessionHandle)?.sendAudio !==
                "function"
        ) {
            throw new Error(
                typeof result.message === "string"
                    ? result.message
                    : "Agent session failed",
            );
        }
        return result.data as IVoiceSessionHandle;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Lifecycle — idempotent, safe to call from socket close/error, timers, model close
    // ─────────────────────────────────────────────────────────────────────────
    public close(reason: EndReason = "caller_hangup", code = 1000): void {
        if (this.state === "closed") return;
        this.state = "closed";
        this.usage.endedAt = Date.now();

        this.clearTimer("startTimer");
        this.clearTimer("pulseTimer");
        this.clearTimer("idleTimer");
        this.clearTimer("maxTimer");

        try {
            this.agentSession?.close(); // stops Gemini billing immediately
        } catch {
            /* already closed */
        }
        this.agentSession = null;
        this.pending = null;
        this.pendingBytes = 0;

        this.recordUsage(reason);

        if (this.socketClient.readyState === 1)
            this.socketClient.close(code, reason);
    }

    private resetIdle(): void {
        if (!IDLE_HANGUP_SEC || this.state === "closed") return;
        this.clearTimer("idleTimer");
        this.idleTimer = setTimeout(
            () => this.close("idle_timeout"),
            IDLE_HANGUP_SEC * 1000,
        );
    }

    private clearTimer(
        name: "startTimer" | "pulseTimer" | "idleTimer" | "maxTimer",
    ): void {
        const t = this[name];
        if (t) {
            clearTimeout(t);
            clearInterval(t);
        }
        this[name] = null;
    }

    /** Billed time = AI answered -> call end, in BILLING_PULSE_SEC pulses (rounded up). */
    private recordUsage(endReason: EndReason): void {
        const { connectedAt, answeredAt, endedAt, userBytes16k, aiBytes24k } =
            this.usage;
        const billedMs = answeredAt ? endedAt - answeredAt : 0;

        const record = {
            exId: this.exId,
            orgId: this.clientData.orgId,
            agentId: this.clientData.agentId,
            consumerUnitId: this.clientData.consumerUnitId,
            callerNumber: this.call.callerIdNumber,
            callerName: this.call.callerIdName,
            connectedAt: new Date(connectedAt),
            answeredAt: answeredAt ? new Date(answeredAt) : null,
            endedAt: new Date(endedAt),
            billedSeconds: Math.ceil(billedMs / 1000),
            pulses:
                billedMs > 0
                    ? Math.ceil(billedMs / (BILLING_PULSE_SEC * 1000))
                    : 0,
            pulseSec: BILLING_PULSE_SEC,
            userAudioSec: +(userBytes16k / 32000).toFixed(2),
            aiAudioSec: +(aiBytes24k / 48000).toFixed(2),
            endReason,
            audioFormat: this.codec.label,
        };

        // TODO: persist to your billing store (DB / RabbitMQ). Keep it fire-and-forget,
        // with a fallback (file/queue) so a DB outage never loses a billed call.
        logger.info(`[voice ${this.exId}] call ended`, record);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// AUDIO — any PCM-family format <-> model PCM16 (16kHz in / 24kHz out)
// ═════════════════════════════════════════════════════════════════════════════
type AudioEncoding = "mulaw" | "alaw" | "pcm16" | "f32";

interface AudioFormat {
    encoding: AudioEncoding;
    sampleRate: number;
    channels: number;
    outEncoding: AudioEncoding;
    outSampleRate: number;
    outChannels: number;
}

const MODEL_IN_RATE = 16000;
const MODEL_OUT_RATE = 24000;
const BYTES_PER_SAMPLE: Record<AudioEncoding, number> = {
    mulaw: 1,
    alaw: 1,
    pcm16: 2,
    f32: 4,
};

const ENCODING_ALIASES: Record<AudioEncoding, string[]> = {
    mulaw: [
        "mulaw",
        "ulaw",
        "u-law",
        "pcmu",
        "g711_ulaw",
        "audio/x-mulaw",
        "audio/mulaw",
        "audio/pcmu",
    ],
    alaw: [
        "alaw",
        "a-law",
        "pcma",
        "g711_alaw",
        "audio/x-alaw",
        "audio/alaw",
        "audio/pcma",
    ],
    pcm16: [
        "pcm16",
        "pcm",
        "linear16",
        "l16",
        "slin",
        "slin16",
        "s16le",
        "pcm_s16le",
        "audio/l16",
        "audio/pcm",
    ],
    f32: ["f32", "f32le", "float32", "pcm_f32le"],
};

function normEncoding(e: unknown): AudioEncoding | null {
    if (e == null || e === "") return null;
    const s = String(e).toLowerCase().split(";")[0].trim();
    for (const [k, list] of Object.entries(ENCODING_ALIASES))
        if (list.includes(s)) return k as AudioEncoding;
    return null;
}

/** Start-event mediaFormat -> full format (reply in the same format). Invalid -> null (keep default). */
function resolveFormat(mf: any): AudioFormat | null {
    const encoding = normEncoding(mf.encoding) ?? DEFAULT_FORMAT.encoding;
    const sampleRate = Number(
        mf.sampleRate ??
            String(mf.encoding ?? "").match(/rate=(\d+)/i)?.[1] ??
            DEFAULT_FORMAT.sampleRate,
    );
    const channels = Number(mf.channels ?? 1);
    if (
        !Number.isInteger(sampleRate) ||
        sampleRate < 8000 ||
        sampleRate > 96000 ||
        (channels !== 1 && channels !== 2)
    )
        return null;
    return {
        encoding,
        sampleRate,
        channels,
        outEncoding: encoding,
        outSampleRate: sampleRate,
        outChannels: channels,
    };
}

// G.711 lookup tables (built once per process)
const MULAW_DECODE = new Int16Array(256);
const ALAW_DECODE = new Int16Array(256);
const MULAW_ENCODE = new Uint8Array(65536); // index = int16 & 0xffff
const ALAW_ENCODE = new Uint8Array(65536);
(() => {
    for (let i = 0; i < 256; i++) {
        const u = ~i & 0xff;
        const exp = (u >> 4) & 7;
        const s = ((((u & 0x0f) << 3) + 0x84) << exp) - 0x84;
        MULAW_DECODE[i] = u & 0x80 ? -s : s;

        const a = i ^ 0x55;
        let t = (a & 0x0f) << 4;
        const seg = (a & 0x70) >> 4;
        if (seg === 0) t += 8;
        else if (seg === 1) t += 0x108;
        else t = (t + 0x108) << (seg - 1);
        ALAW_DECODE[i] = a & 0x80 ? t : -t;
    }
    const SEG_END = [0x1f, 0x3f, 0x7f, 0xff, 0x1ff, 0x3ff, 0x7ff, 0xfff];
    for (let i = 0; i < 65536; i++) {
        const pcm = i >= 32768 ? i - 65536 : i;

        let s = pcm;
        const sign = s < 0 ? 0x80 : 0;
        if (sign) s = -s;
        if (s > 32635) s = 32635;
        s += 0x84;
        let exp = 7;
        for (let mask = 0x4000; (s & mask) === 0 && exp > 0; exp--, mask >>= 1);
        MULAW_ENCODE[i] =
            ~(sign | (exp << 4) | ((s >> (exp + 3)) & 0x0f)) & 0xff;

        let a = pcm >> 3;
        let mask: number;
        if (a >= 0) mask = 0xd5;
        else {
            mask = 0x55;
            a = -a - 1;
        }
        let seg = 0;
        while (seg < 8 && a > SEG_END[seg]) seg++;
        ALAW_ENCODE[i] =
            seg >= 8
                ? 0x7f ^ mask
                : ((seg << 4) | ((seg < 2 ? a >> 1 : a >> seg) & 0x0f)) ^ mask;
    }
})();

/** Stateful linear-interpolation resampler with moving-average low-pass when downsampling. */
class Resampler {
    private readonly same: boolean;
    private readonly step: number;
    private readonly w: number;
    private t = 0;
    private hist: number | null = null;
    private lpHist: Float32Array;

    constructor(inRate: number, outRate: number) {
        this.same = inRate === outRate;
        this.step = inRate / outRate;
        this.w = this.step > 1 ? Math.max(1, Math.floor(this.step)) : 1;
        this.lpHist = new Float32Array(this.w - 1);
    }

    reset(): void {
        this.t = 0;
        this.hist = null;
        this.lpHist = new Float32Array(this.w - 1);
    }

    private lowpass(x: Float32Array): Float32Array {
        const w = this.w;
        if (w === 1) return x;
        const h = this.lpHist.length;
        const src = new Float32Array(h + x.length);
        src.set(this.lpHist);
        src.set(x, h);
        const out = new Float32Array(x.length);
        let sum = 0;
        for (let i = 0; i < w - 1; i++) sum += src[i];
        for (let i = 0; i < x.length; i++) {
            sum += src[i + w - 1];
            out[i] = sum / w;
            sum -= src[i];
        }
        this.lpHist = src.slice(src.length - h);
        return out;
    }

    process(input: Float32Array): Float32Array {
        if (this.same || !input.length) return input;
        const x = this.lowpass(input);
        let buf = x;
        if (this.hist !== null) {
            buf = new Float32Array(x.length + 1);
            buf[0] = this.hist;
            buf.set(x, 1);
        }
        const last = buf.length - 1;
        const n = last > this.t ? Math.ceil((last - this.t) / this.step) : 0;
        const out = new Float32Array(n);
        let t = this.t;
        let j = 0;
        for (; j < n; j++, t += this.step) {
            const i = t | 0;
            if (i + 1 > last) break;
            out[j] = buf[i] + (buf[i + 1] - buf[i]) * (t - i);
        }
        this.t = t - last;
        this.hist = buf[last];
        return j === n ? out : out.subarray(0, j);
    }
}

class AudioCodec {
    readonly label: string;
    private readonly inFrame: number;
    private readonly inPass: boolean;
    private readonly outPass: boolean;
    private readonly inRes: Resampler;
    private readonly outRes: Resampler;
    private inRem = Buffer.alloc(0);
    private outRem = Buffer.alloc(0);

    constructor(private readonly f: AudioFormat) {
        this.label = `${f.encoding}/${f.sampleRate}/${f.channels}ch`;
        this.inFrame = BYTES_PER_SAMPLE[f.encoding] * f.channels;
        this.inPass =
            f.encoding === "pcm16" &&
            f.sampleRate === MODEL_IN_RATE &&
            f.channels === 1;
        this.outPass =
            f.outEncoding === "pcm16" &&
            f.outSampleRate === MODEL_OUT_RATE &&
            f.outChannels === 1;
        this.inRes = new Resampler(f.sampleRate, MODEL_IN_RATE);
        this.outRes = new Resampler(MODEL_OUT_RATE, f.outSampleRate);
    }

    /** Keep whole frames only; carry leftover bytes to the next chunk. */
    private static align(
        buf: Buffer,
        rem: Buffer,
        frame: number,
    ): [Buffer, Buffer] {
        if (rem.length) buf = Buffer.concat([rem, buf]);
        const usable = buf.length - (buf.length % frame);
        return [buf.subarray(0, usable), Buffer.from(buf.subarray(usable))];
    }

    /** Caller audio -> PCM16 LE 16kHz mono */
    fromCaller(raw: Buffer): Buffer {
        let buf: Buffer;
        [buf, this.inRem] = AudioCodec.align(raw, this.inRem, this.inFrame);
        if (this.inPass || !buf.length) return buf;

        const { encoding, channels } = this.f;
        const n = buf.length / this.inFrame;
        const mono = new Float32Array(n);
        for (let i = 0; i < n; i++) {
            let sum = 0;
            for (let c = 0; c < channels; c++) {
                const idx = i * channels + c;
                switch (encoding) {
                    case "mulaw":
                        sum += MULAW_DECODE[buf[idx]] / 32768;
                        break;
                    case "alaw":
                        sum += ALAW_DECODE[buf[idx]] / 32768;
                        break;
                    case "pcm16":
                        sum += buf.readInt16LE(idx * 2) / 32768;
                        break;
                    case "f32":
                        sum += buf.readFloatLE(idx * 4);
                        break;
                }
            }
            mono[i] = sum / channels;
        }

        const res = this.inRes.process(mono);
        const out = Buffer.allocUnsafe(res.length * 2);
        for (let i = 0; i < res.length; i++)
            out.writeInt16LE(toInt16(res[i]), i * 2);
        return out;
    }

    /** PCM16 LE 24kHz mono -> caller's output format */
    toCaller(pcm24k: Buffer): Buffer {
        let buf: Buffer;
        [buf, this.outRem] = AudioCodec.align(pcm24k, this.outRem, 2);
        if (this.outPass || !buf.length) return buf;

        const n = buf.length >> 1;
        const x = new Float32Array(n);
        for (let i = 0; i < n; i++) x[i] = buf.readInt16LE(i * 2) / 32768;
        const res = this.outRes.process(x);

        const { outEncoding, outChannels } = this.f;
        const out = Buffer.allocUnsafe(
            res.length * BYTES_PER_SAMPLE[outEncoding] * outChannels,
        );
        for (let i = 0; i < res.length; i++) {
            const s16 = toInt16(res[i]);
            for (let c = 0; c < outChannels; c++) {
                const idx = i * outChannels + c;
                switch (outEncoding) {
                    case "mulaw":
                        out[idx] = MULAW_ENCODE[s16 & 0xffff];
                        break;
                    case "alaw":
                        out[idx] = ALAW_ENCODE[s16 & 0xffff];
                        break;
                    case "pcm16":
                        out.writeInt16LE(s16, idx * 2);
                        break;
                    case "f32":
                        out.writeFloatLE(
                            Math.max(-1, Math.min(1, res[i])),
                            idx * 4,
                        );
                        break;
                }
            }
        }
        return out;
    }

    /** Barge-in: drop partial output state so stale audio doesn't leak into the next turn. */
    resetOut(): void {
        this.outRem = Buffer.alloc(0);
        this.outRes.reset();
    }
}

function toInt16(f: number): number {
    const s = Math.round(f * 32768);
    return s > 32767 ? 32767 : s < -32768 ? -32768 : s;
}
