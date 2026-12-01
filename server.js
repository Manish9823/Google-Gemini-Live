// server.js — WebSocket bridge: Browser <-> LangGraph <-> Gemini Live (with tools)
import "dotenv/config";
import express from "express";
import http from "node:http";
import path from "node:path";
import crypto from "node:crypto";
import { appendFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";
import { GoogleGenAI, Modality, Type } from "@google/genai";
import { StateGraph, Annotation, START, END } from "@langchain/langgraph";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = 8081;
const MODEL = process.env.GEMINI_MODEL || "gemini-3.8-live";
const MILESTONE_FILE = path.join(__dirname, "milestones.txt");

const greeting = 'Hello welome to the Tata Nexon Support system, how can i help you today';

// SDK 3.x defaults to API "v1", but the Live API endpoint is on "v1beta"
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY, apiVersion: "v1beta" });

// ═════════════════════════════════════════════════════════════
// SIMULATED KNOWLEDGE BASE (RAG) — sample data, replace with real source
// ═════════════════════════════════════════════════════════════
const VEHICLE_DOCS = [
    `Tata Nexon Petrol Smart: Entry variant. 1.2L turbo petrol engine, 120 PS, 170 Nm. 5-speed manual. Features: 6 airbags, ESP, LED DRLs, projector headlamps, power windows. Sample ex-showroom price: Rs 8.0 lakh. Claimed mileage around 17 km/l. Best for first-time buyers on a budget.`,
    `Tata Nexon Petrol Pure: 1.2L turbo petrol, manual and AMT options. Adds 7-inch touchscreen with Android Auto and Apple CarPlay, steering mounted controls, rear AC vents. Sample ex-showroom price: Rs 9.5 lakh. Good value city car for small families.`,
    `Tata Nexon Petrol Creative: 1.2L turbo petrol with 6-speed manual, AMT or 7-speed DCA (dual clutch automatic). Features: 10.25-inch touchscreen, 360 degree camera, auto climate control, cruise control, wireless charger. Sample ex-showroom price: Rs 11.0 lakh.`,
    `Tata Nexon Petrol Fearless: Top variant. 1.2L turbo petrol, DCA automatic available. Features: ventilated front seats, JBL 9-speaker sound system, panoramic sunroof, 10.25-inch digital cluster, air purifier, sequential LED tail lamps. Sample ex-showroom price: Rs 13.5 lakh.`,
    `Tata Nexon Diesel: 1.5L turbo diesel engine, 115 PS, 260 Nm torque. 6-speed manual or AMT. Claimed mileage around 23 km/l. Ideal for highway driving and high monthly running. Available from Smart Plus to Fearless variants. Sample ex-showroom price: Rs 10.0 to 15.5 lakh.`,
    `Tata Nexon CNG: 1.2L turbo petrol with factory-fitted twin-cylinder CNG, giving usable boot space. 6-speed manual. Claimed efficiency around 24 km/kg. Very low running cost for daily city commuters. Sample ex-showroom price: Rs 9.0 to 14.5 lakh.`,
    `Tata Nexon EV Medium Range: Electric motor, 30 kWh battery, claimed range around 325 km. Single-speed automatic. Fast charging 10 to 80 percent in about 56 minutes. Zero tailpipe emissions, very low running cost. Sample ex-showroom price: Rs 12.5 lakh.`,
    `Tata Nexon EV Long Range: 45 kWh battery, claimed range around 489 km, 145 PS motor. Features: V2L (vehicle to load), V2V charging, 12.3-inch touchscreen, Arcade.ev app suite, ventilated seats. Sample ex-showroom price: Rs 14.5 to 17.5 lakh.`,
    `Tata Nexon Safety: 5-star Global NCAP and Bharat NCAP safety rating for adult and child occupant protection. 6 airbags standard across all variants, ESP, ISOFIX child seat mounts, hill hold control, tyre pressure monitoring on higher variants.`,
    `Tata Nexon Warranty and Service: Standard warranty 3 years or 1,00,000 km. EV battery warranty 8 years or 1,60,000 km. Extended warranty and annual maintenance packages available at dealerships. Service interval every 10,000 km or 12 months.`,
    `Tata Nexon Colours: Available in Flame Red, Pristine White, Daytona Grey, Creative Ocean, Fearless Purple, Pure Grey and dual-tone options with a black roof on higher variants.`,
];

// ═════════════════════════════════════════════════════════════
// TOOL IMPLEMENTATIONS
// ═════════════════════════════════════════════════════════════

// 1) EMI calculator
function calculateEmi({ vehiclePrice, downPayment = 0, annualInterestRate, tenureMonths }) {
    const principal = Math.max(0, Number(vehiclePrice) - Number(downPayment));
    const n = Math.max(1, Math.round(Number(tenureMonths)));
    const r = Number(annualInterestRate) / 12 / 100;

    const emi = r === 0 ? principal / n : (principal * r * (1 + r) ** n) / ((1 + r) ** n - 1);
    const totalPayable = emi * n;

    return {
        loanAmount: Math.round(principal),
        monthlyEmi: Math.round(emi),
        tenureMonths: n,
        annualInterestRate: Number(annualInterestRate),
        totalInterest: Math.round(totalPayable - principal),
        totalPayable: Math.round(totalPayable),
        currency: "INR",
    };
}

// 2) RAG search — keyword regex match over raw text, ranked by hit count
function searchVehicleInfo({ query }) {
    const STOP = new Set(["the", "a", "an", "is", "of", "and", "or", "for", "in", "on", "to", "what", "how", "tell", "me", "about", "does", "do", "it", "with", "nexon", "tata"]);
    const words = String(query || "")
        .toLowerCase()
        .split(/[^a-z0-9.]+/)
        .filter((w) => w.length > 1 && !STOP.has(w));

    if (!words.length) return { matches: [], note: "Query too vague. Ask the customer for more detail." };

    const escaped = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const regex = new RegExp(`\\b(${escaped.join("|")})`, "gi");

    const ranked = VEHICLE_DOCS
        .map((text) => ({ text, score: (text.match(regex) || []).length }))
        .filter((d) => d.score > 0)
        .sort((a, b) => b.score - a.score)
        .slice(0, 3)
        .map((d) => d.text);

    return ranked.length
        ? { matches: ranked, note: "Prices are sample data. Mention that on-road price varies by city." }
        : { matches: [], note: "No matching info found. Offer to connect the customer with a dealer." };
}

// 3) Milestone logger — appends one JSON line per event (fire-and-forget, never blocks the reply)
function logMilestone({ type, value, note = "" }, sessionId) {
    const entry = { ts: new Date().toISOString(), sessionId, type, value, note };
    appendFile(MILESTONE_FILE, JSON.stringify(entry) + "\n").catch((e) =>
        console.error("[milestone] write failed:", e.message)
    );
    console.log(`[milestone] ${type}: ${value}`);
    return { logged: true };
}

// ═════════════════════════════════════════════════════════════
// TOOL DECLARATIONS (what Gemini sees)
// ═════════════════════════════════════════════════════════════
const TOOL_DECLARATIONS = [
    {
        name: "calculate_emi",
        description: "Calculate the monthly car loan EMI. Use when the customer asks about EMI, monthly payments or financing.",
        parameters: {
            type: Type.OBJECT,
            properties: {
                vehiclePrice: { type: Type.NUMBER, description: "Vehicle price in INR, e.g. 1100000 for 11 lakh" },
                downPayment: { type: Type.NUMBER, description: "Down payment in INR. 0 if not mentioned." },
                annualInterestRate: { type: Type.NUMBER, description: "Annual interest rate in percent. Use 9 if customer doesn't know." },
                tenureMonths: { type: Type.NUMBER, description: "Loan tenure in months. Use 60 if not mentioned." },
            },
            required: ["vehiclePrice", "annualInterestRate", "tenureMonths"],
        },
    },
    {
        name: "search_vehicle_info",
        description: "Search the Tata Nexon knowledge base for variants, engines, features, mileage, range, safety, warranty, colours and sample prices. Always use this before stating any spec or price.",
        parameters: {
            type: Type.OBJECT,
            properties: {
                query: { type: Type.STRING, description: "Keywords to search, e.g. 'EV range battery' or 'diesel mileage'" },
            },
            required: ["query"],
        },
    },
    {
        name: "log_milestone",
        description: "Silently record an important fact about the customer the moment you learn it. Do not tell the customer you are logging.",
        parameters: {
            type: Type.OBJECT,
            properties: {
                type: {
                    type: Type.STRING,
                    enum: ["budget", "interested_vehicle", "fuel_preference", "usage", "family_size", "customer_name", "phone", "city", "test_drive_request", "finance_interest", "objection", "other"],
                    description: "Category of the milestone",
                },
                value: { type: Type.STRING, description: "The fact, e.g. '12 lakh', 'Nexon EV Long Range', 'Pune'" },
                note: { type: Type.STRING, description: "Optional short context" },
            },
            required: ["type", "value"],
        },
    },
];

// Appended to every user prompt so the model knows how to use the tools
const TOOL_INSTRUCTIONS = `

TOOLS
- Before stating any spec, feature or price, call search_vehicle_info and answer only from its results.
- When the customer asks about EMI or monthly payment, call calculate_emi. Say amounts in lakh and rupees, rounded.
- Whenever you learn budget, preferred vehicle or fuel, usage, family size, name, phone, city, test drive or finance interest, or an objection, call log_milestone immediately. Never mention logging.
- While a tool runs, you may say a short filler like "one moment".`;

// ═════════════════════════════════════════════════════════════
// LANGGRAPH #1 — tool execution: START -> router -> tool node -> END
// ═════════════════════════════════════════════════════════════
const ToolState = Annotation.Root({
    call: Annotation(),       // { id, name, args }
    sessionId: Annotation(),
    result: Annotation(),
});

const toolGraph = new StateGraph(ToolState)
    .addNode("emi", (s) => ({ result: calculateEmi(s.call.args || {}) }))
    .addNode("rag", (s) => ({ result: searchVehicleInfo(s.call.args || {}) }))
    .addNode("milestone", (s) => ({ result: logMilestone(s.call.args || {}, s.sessionId) }))
    .addNode("unknown", (s) => ({ result: { error: `Unknown tool: ${s.call.name}` } }))
    .addConditionalEdges(START, (s) => {
        switch (s.call.name) {
            case "calculate_emi": return "emi";
            case "search_vehicle_info": return "rag";
            case "log_milestone": return "milestone";
            default: return "unknown";
        }
    })
    .addEdge("emi", END)
    .addEdge("rag", END)
    .addEdge("milestone", END)
    .addEdge("unknown", END)
    .compile();

// ═════════════════════════════════════════════════════════════
// LANGGRAPH #2 — session setup: START -> buildConfig -> connectGemini -> END
// ═════════════════════════════════════════════════════════════
const SessionState = Annotation.Root({
    prompt: Annotation(),
    voice: Annotation(),
    client: Annotation(),
    sessionId: Annotation(),
    liveConfig: Annotation(),
    session: Annotation(),
});

function buildConfig(state) {
    const basePrompt = state.prompt || "You are a helpful, concise voice assistant.";
    return {
        liveConfig: {
            responseModalities: [Modality.AUDIO],
            systemInstruction: basePrompt + TOOL_INSTRUCTIONS,
            speechConfig: {
                voiceConfig: { prebuiltVoiceConfig: { voiceName: state.voice || "Puck" } },
            },
            tools: [{ functionDeclarations: TOOL_DECLARATIONS }],
            inputAudioTranscription: {},
            outputAudioTranscription: {},
        },
    };
}

async function connectGemini(state) {
    const { client, sessionId } = state;
    const sendJson = (obj) => client.readyState === 1 && client.send(JSON.stringify(obj));
    let session = null;
    const earlyToolCalls = []; // tool calls that arrive before `session` is assigned

    // Run all calls through the tool graph in parallel, then reply once
    async function handleToolCall(toolCall) {
        const calls = toolCall.functionCalls || [];
        const functionResponses = await Promise.all(
            calls.map(async (call) => {
                const t0 = Date.now();
                let result;
                try {
                    ({ result } = await toolGraph.invoke({ call, sessionId }));
                } catch (e) {
                    result = { error: e.message };
                }
                console.log(`[tool] ${call.name}(${JSON.stringify(call.args)}) -> ${Date.now() - t0}ms`);
                sendJson({ type: "tool", name: call.name, args: call.args, result });
                return { id: call.id, name: call.name, response: { result } };
            })
        );
        session.sendToolResponse({ functionResponses });
    }

    session = await ai.live.connect({
        model: MODEL,
        config: state.liveConfig,
        callbacks: {
            onopen: () => {
                console.log(`[gemini] opened (model: ${MODEL}, session: ${sessionId})`);
                sendJson({ type: "ready" });
            },
            onmessage: (msg) => {
                // Tool calls
                if (msg.toolCall) {
                    if (session) handleToolCall(msg.toolCall);
                    else earlyToolCalls.push(msg.toolCall);
                    return;
                }
                if (msg.toolCallCancellation) {
                    console.log("[tool] cancelled:", msg.toolCallCancellation.ids);
                    return;
                }

                const sc = msg.serverContent;
                if (!sc) return;

                // Audio out: base64 PCM16 @ 24kHz -> raw binary to browser
                const parts = sc.modelTurn?.parts;
                if (parts) {
                    for (const p of parts) {
                        if (p.inlineData?.data && client.readyState === 1) {
                            client.send(Buffer.from(p.inlineData.data, "base64"), { binary: true });
                        }
                    }
                }

                if (sc.interrupted) sendJson({ type: "interrupted" });
                if (sc.turnComplete) sendJson({ type: "turnComplete" });
                if (sc.inputTranscription?.text) sendJson({ type: "userText", text: sc.inputTranscription.text });
                if (sc.outputTranscription?.text) sendJson({ type: "aiText", text: sc.outputTranscription.text });
            },
            onerror: (e) => {
                console.error("[gemini] error:", e?.message || e);
                sendJson({ type: "error", message: e?.message || "Gemini error" });
            },
            onclose: (e) => {
                console.log(`[gemini] closed — code: ${e?.code}, reason: ${e?.reason || "(none)"}`);
                sendJson({ type: "closed", reason: `code ${e?.code} ${e?.reason || ""}`.trim() });
                if (client.readyState === 1) client.close();
            },
        },
    });

    for (const tc of earlyToolCalls) handleToolCall(tc);

    // Agent speaks first: say the greeting word for word, then wait for the caller
    if (greeting) {
        session.sendClientContent({
            turns: [{
                role: "user",
                parts: [{ text: `The call has just connected. Greet the caller by saying exactly this, word for word, nothing more: "${greeting}"` }],
            }],
            turnComplete: true,
        });
    }

    return { session };
}

const sessionGraph = new StateGraph(SessionState)
    .addNode("buildConfig", buildConfig)
    .addNode("connectGemini", connectGemini)
    .addEdge(START, "buildConfig")
    .addEdge("buildConfig", "connectGemini")
    .addEdge("connectGemini", END)
    .compile();

// ═════════════════════════════════════════════════════════════
// HTTP + WebSocket server
// ═════════════════════════════════════════════════════════════
const app = express();
app.get("/", (_req, res) => res.sendFile(path.join(__dirname, "index.html")));
const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: "/ws", perMessageDeflate: false });

wss.on("connection", (client) => {
    const sessionId = crypto.randomUUID();
    let session = null;
    let pending = [];

    const sendAudio = (buf) =>
        session.sendRealtimeInput({
            audio: { data: buf.toString("base64"), mimeType: "audio/pcm;rate=16000" },
        });

    client.on("message", async (data, isBinary) => {
        // Hot path: mic audio straight to Gemini, no graph
        if (isBinary) {
            if (session) sendAudio(data);
            else if (pending) pending.push(data);
            return;
        }

        let msg;
        try { msg = JSON.parse(data.toString()); } catch { return; }

        if (msg.type === "start" && !session) {
            try {
                const result = await sessionGraph.invoke({
                    prompt: msg.prompt,
                    voice: msg.voice,
                    client,
                    sessionId,
                });
                session = result.session;
                for (const buf of pending) sendAudio(buf);
                pending = null;
            } catch (err) {
                console.error("[graph] connect failed:", err);
                client.send(JSON.stringify({ type: "error", message: err.message }));
                client.close();
            }
        }

        if (msg.type === "stop") client.close();
    });

    client.on("close", () => {
        try { session?.close(); } catch { }
        session = null;
        pending = null;
    });
});

server.listen(PORT, () => {
    console.log(`Listening on http://localhost:${PORT}  (model: ${MODEL})`);
});