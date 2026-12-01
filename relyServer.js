// relay.js — forwards everything hitting this machine to another public URL
// Usage:
//   npm install ws
//   TARGET=wss://colleague-url.example.com PORT=8080 node relay.js
//
// - WebSocket: path, query string, headers and subprotocols are passed through;
//   messages (text and binary) and close codes are relayed both ways.
// - Plain HTTP requests (any method) are also forwarded.

import http from 'http';
import https from 'https';
import { WebSocketServer, WebSocket } from 'ws';

const PORT = Number(process.env.PORT || 8080);
// const TARGET = process.env.TARGET || 'wss://colleague-public-url.example.com';
const API_KEY = 'key';

const target = new URL(TARGET);
const secure = ['wss:', 'https:'].includes(target.protocol);
const HTTP_BASE = `${secure ? 'https' : 'http'}://${target.host}`;
const WS_BASE = `${secure ? 'wss' : 'ws'}://${target.host}`;

// Headers the ws library generates itself, or that must not be copied
const WS_SKIP = new Set([
    'host', 'connection', 'upgrade',
    'sec-websocket-key', 'sec-websocket-version',
    'sec-websocket-extensions', 'sec-websocket-protocol',
]);

let seq = 0;
const log = (id, ...a) => console.log(new Date().toISOString(), `[#${id}]`, ...a);

// Close codes that are legal to send on the wire
const validCode = (c) =>
    (c >= 1000 && c <= 1003) || (c >= 1007 && c <= 1014) || (c >= 3000 && c <= 4999);

// ---------- HTTP relay ----------
const server = http.createServer((req, res) => {
    const id = ++seq;
    const url = new URL(req.url, HTTP_BASE);
    const headers = { ...req.headers, host: target.host };
    delete headers.connection;

    log(id, 'HTTP', req.method, req.url, '->', url.href);

    const proxyReq = (secure ? https : http).request(
        url,
        { method: req.method, headers },
        (proxyRes) => {
            res.writeHead(proxyRes.statusCode, proxyRes.headers);
            proxyRes.pipe(res);
        }
    );

    proxyReq.on('error', (err) => {
        log(id, 'HTTP upstream error:', err.message);
        if (!res.headersSent) res.writeHead(502, { 'content-type': 'text/plain' });
        res.end('Bad gateway');
    });

    req.pipe(proxyReq);
});

// ---------- WebSocket relay ----------
const wss = new WebSocketServer({ noServer: true });

server.on('upgrade', (req, socket, head) => {
    const id = ++seq;
    const upstreamUrl = WS_BASE + req.url + `&apikey=${API_KEY}`;

    const headers = {};
    for (const [k, v] of Object.entries(req.headers)) {
        if (!WS_SKIP.has(k)) headers[k] = v;
    }
    const protocols = (req.headers['sec-websocket-protocol'] || '')
        .split(',').map((s) => s.trim()).filter(Boolean);

    log(id, 'WS connect', req.url, '->', upstreamUrl);

    // 1) Connect to colleague first, so a rejection there is passed back to the caller
    const upstream = new WebSocket(upstreamUrl, protocols, { headers });
    const pending = []; // messages that arrive from upstream before the client is ready

    const onEarlyMsg = (data, isBinary) => pending.push([data, isBinary]);
    upstream.on('message', onEarlyMsg);

    upstream.on('unexpected-response', (_r, upRes) => {
        log(id, 'Upstream rejected handshake:', upRes.statusCode);
        socket.end(`HTTP/1.1 ${upRes.statusCode} ${upRes.statusMessage}\r\nConnection: close\r\n\r\n`);
    });

    upstream.once('error', (err) => {
        log(id, 'Upstream error before open:', err.message);
        if (!socket.destroyed) socket.end('HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n');
    });

    socket.on('error', () => upstream.terminate());

    // 2) Once upstream is open, accept the incoming client and pipe both ways
    upstream.on('open', () => {
        wss.options.handleProtocols = () => upstream.protocol || false;

        wss.handleUpgrade(req, socket, head, (client) => {
            log(id, 'WS bridged', upstream.protocol ? `(protocol: ${upstream.protocol})` : '');

            upstream.off('message', onEarlyMsg);
            for (const [data, isBinary] of pending) client.send(data, { binary: isBinary });
            pending.length = 0;

            client.on('message', (data, isBinary) => {
                if (upstream.readyState === WebSocket.OPEN) upstream.send(data, { binary: isBinary });
            });
            upstream.on('message', (data, isBinary) => {
                if (client.readyState === WebSocket.OPEN) client.send(data, { binary: isBinary });
            });

            client.on('close', (code, reason) => {
                log(id, 'Client closed', code, reason.toString());
                if (upstream.readyState <= WebSocket.OPEN) {
                    validCode(code) ? upstream.close(code, reason) : upstream.close();
                }
            });
            upstream.on('close', (code, reason) => {
                log(id, 'Upstream closed', code, reason.toString());
                if (client.readyState <= WebSocket.OPEN) {
                    validCode(code) ? client.close(code, reason) : client.close();
                }
            });

            client.on('error', (e) => { log(id, 'Client error:', e.message); upstream.terminate(); });
            upstream.on('error', (e) => { log(id, 'Upstream error:', e.message); client.terminate(); });
        });
    });
});

server.listen(PORT, () => {
    console.log(`Relay listening on :${PORT}  ->  ${WS_BASE} (ws) / ${HTTP_BASE} (http)`);
});