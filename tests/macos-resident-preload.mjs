import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import net from 'node:net';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const testDirectory = dirname(fileURLToPath(import.meta.url));
const launcher = join(testDirectory, '../scripts/launch-with-residents.sh');
const oldChat = 'fictional-old-chat';
const newChat = 'fictional-new-chat';
const encoder = 'fictional-encoder';
const voice = 'fictional/voice';

function fictionalServer() {
    const http = require('node:http');
    const config = JSON.parse(process.env.FICTIONAL_PRELOAD);
    const argv = process.argv.slice(1);
    const report = (record) => process.stdout.write(JSON.stringify(record) + '\n');
    if (config.noListener) {
        setInterval(() => {}, 1000);
        return;
    }

    const row = (id, ready = true) => ({ id, loaded: ready, state: ready ? 'ready' : 'loading' });
    const models = [row(config.defaultChat, !config.chatLoading)];
    if (config.defaultChat !== config.chat) models.push(row(config.chat));
    if (config.alreadyResident) models.push(row(config.encoder), row(config.voice));

    http.createServer(async (request, response) => {
        const chunks = [];
        for await (const chunk of request) chunks.push(chunk);
        const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : null;
        report({ method: request.method, path: request.url, body, noEviction: request.headers['x-mlx-no-eviction'] });
        const send = (data) => response.end(JSON.stringify(data));
        if (request.url === '/v1/models') return send({ data: models });
        if (request.url === '/props') return send({ memory: { available_bytes: config.headroom } });
        if (request.url === '/v1/load-model') {
            const isEncoder = body.model === config.encoderDir;
            const id = isEncoder ? config.encoder : config.voice;
            if (config.rejectLoad === id) {
                response.statusCode = 503;
                return send({ error: 'fictional load refused' });
            }
            if (config.hiddenResident !== id) models.push(row(id));
            if (config.chatChanges === id) models[0] = row('different-default-after-load');
            return send({ model: row(id) });
        }
        if (request.url === '/v1/audio/speech') return send({ warmed: !config.rejectWarm });
        response.statusCode = 404;
        send({ error: 'unexpected request' });
    }).listen(Number(argv[argv.indexOf('--port') + 1]), config.listenHost ?? '127.0.0.1', () => {
        report({ pid: process.pid, argv });
    });
}

async function listen(server) {
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    return server.address().port;
}

async function run(t, behavior = {}) {
    const directory = mkdtempSync(join(testDirectory, '.resident-preload-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const encoderDir = join(directory, 'fictional encoder');
    const voiceDir = join(directory, 'fictional voice');
    for (const path of [encoderDir, voiceDir]) {
        mkdirSync(path);
        if (!(behavior.missingVoiceConfig && path === voiceDir)) {
            writeFileSync(join(path, 'config.json'), '{}');
        }
    }
    const executable = join(directory, 'fictional-native');
    const source = '(' + fictionalServer.toString() + ')()';
    const quote = (value) => "'" + value.replaceAll("'", "'\\''") + "'";
    writeFileSync(executable, '#!/bin/sh\nexec ' + quote(process.execPath) +
        ' -e ' + quote(source) + ' -- "$@"\n', { mode: 0o700 });

    const portProbe = net.createServer();
    let foreignConnections = 0;
    portProbe.on('connection', (socket) => {
        foreignConnections += 1;
        socket.destroy();
    });
    const port = await listen(portProbe);
    const chat = behavior.chat ?? newChat;
    const options = {
        chat, defaultChat: chat, encoder, voice, encoderDir, voiceDir,
        headroom: 9 * 1024 ** 3, ...behavior,
    };
    if (options.noListener) {
        t.after(() => new Promise((resolve) => portProbe.close(resolve)));
    } else {
        await new Promise((resolve) => portProbe.close(resolve));
    }
    const nativeArgv = ['--model', 'fictional-chat-path', '--serve', '--host',
        options.nativeHost ?? '127.0.0.1', '--port', String(port), '--ctx-size', '262144', '--max-concurrent', '4'];
    const child = spawn('/bin/sh', [launcher, behavior.attempts ?? '4', chat, encoder, encoderDir, voice, voiceDir, '--',
        executable, ...nativeArgv], {
        env: { ...process.env, FICTIONAL_PRELOAD: JSON.stringify(options) },
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    const closed = once(child, 'close');
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => { stdout += chunk; });
    t.after(async () => {
        child.kill();
        await closed;
    });
    const diagnostic = await new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(new Error('No final launcher diagnostic: ' + stderr)), 20000);
        const finish = (error, line) => {
            clearTimeout(timeout);
            if (error) reject(error);
            else resolve(line);
        };
        child.stderr.on('data', (chunk) => {
            stderr += chunk;
            const final = stderr.split('\n').slice(0, -1).find((line) => line.startsWith('resident preload: '));
            if (final) finish(null, final);
        });
        child.on('error', (error) => finish(error));
        child.on('close', () => finish(new Error('Launcher closed: ' + stderr)));
    });
    const records = stdout.trim().split('\n').filter(Boolean).map((line) => JSON.parse(line));
    const server = records.find((record) => record.pid);
    if (server) assert.deepEqual(server, { pid: child.pid, argv: nativeArgv });
    return { diagnostic, server, calls: records.filter((record) => record.method),
        foreignConnections, encoderDir, voiceDir };
}

const writes = (result) => result.calls.filter(({ method }) => method === 'POST');

for (const chat of [oldChat, newChat]) {
    test(chat + ' warms encoder then voice on the original native PID', async (t) => {
        const result = await run(t, { chat });
        assert.ok(result.server);
        assert.equal(result.diagnostic, 'resident preload: reference warmed');
        assert.deepEqual(writes(result), [
            { path: '/v1/load-model', method: 'POST', body: { model: result.encoderDir, default: false }, noEviction: 'true' },
            { path: '/v1/load-model', method: 'POST', body: { model: result.voiceDir, default: false } },
            { path: '/v1/audio/speech', method: 'POST', body: { model: voice, warm_only: true } },
        ]);
        assert.deepEqual(result.calls.map(({ path }) => path), [
            '/v1/models', '/v1/load-model', '/v1/models', '/props',
            '/v1/load-model', '/v1/models', '/v1/audio/speech',
        ]);
    });
}

test('a foreign PID is refused before HTTP', async (t) => {
    const result = await run(t, { noListener: true });
    assert.equal(result.diagnostic, 'resident preload: listener ownership mismatch');
    assert.equal(result.foreignConnections, 0);
});

test('a wildcard listener on the same PID is refused before HTTP', async (t) => {
    const result = await run(t, { listenHost: '0.0.0.0' });
    assert.equal(result.diagnostic, 'resident preload: listener ownership mismatch');
    assert.deepEqual(result.calls, []);
});

test('a different ready default is refused even with the configured chat also ready', async (t) => {
    const result = await run(t, { defaultChat: oldChat });
    assert.equal(result.diagnostic, 'resident preload: configured chat is not the ready default');
    assert.deepEqual(writes(result), []);
});

test('an incomplete default is bounded without loading companions', async (t) => {
    const result = await run(t, { chatLoading: true, attempts: '3' });
    assert.equal(result.diagnostic, 'resident preload: chat readiness not observed');
    assert.ok(result.calls.some(({ path }) => path === '/v1/models'));
    assert.deepEqual(writes(result), []);
});

test('an encoder load response alone does not admit voice', async (t) => {
    const result = await run(t, { hiddenResident: encoder });
    assert.equal(result.diagnostic, 'resident preload: encoder readiness not confirmed');
    assert.equal(writes(result).length, 1);
});

test('voice load is withheld at the existing headroom boundary', async (t) => {
    const result = await run(t, { headroom: 8 * 1024 ** 3 });
    assert.equal(result.diagnostic, 'resident preload: insufficient voice headroom');
    assert.equal(writes(result).length, 1);
});

test('an encoder load refusal is terminal with no fallback', async (t) => {
    const result = await run(t, { rejectLoad: encoder });
    assert.equal(result.diagnostic, 'resident preload: encoder load failed or unconfirmed');
    assert.equal(writes(result).length, 1);
});

test('a voice load refusal does not issue a warm request', async (t) => {
    const result = await run(t, { rejectLoad: voice });
    assert.equal(result.diagnostic, 'resident preload: voice load failed or unconfirmed');
    assert.equal(writes(result).length, 2);
});

test('missing voice config does not prevent chat startup or send a voice load', async (t) => {
    const result = await run(t, { missingVoiceConfig: true });
    assert.ok(result.server);
    assert.equal(result.diagnostic, 'resident preload: voice load failed or unconfirmed');
    assert.equal(writes(result).length, 1);
});

test('a changed default after voice load withholds warm-up', async (t) => {
    const result = await run(t, { chatChanges: voice });
    assert.equal(result.diagnostic, 'resident preload: voice or companion readiness not confirmed');
    assert.equal(writes(result).length, 2);
});

test('already-resident companions are not loaded a second time', async (t) => {
    const result = await run(t, { alreadyResident: true });
    assert.equal(result.diagnostic, 'resident preload: reference warmed');
    assert.deepEqual(writes(result).map(({ path }) => path), ['/v1/audio/speech']);
});

test('an unconfirmed preset warm is reported without another attempt', async (t) => {
    const result = await run(t, { rejectWarm: true });
    assert.equal(result.diagnostic, 'resident preload: preset warm failed or unconfirmed');
    assert.equal(writes(result).filter(({ path }) => path === '/v1/audio/speech').length, 1);
});

test('non-loopback native arguments are rejected before launch', async (t) => {
    const result = await run(t, { nativeHost: '0.0.0.0' });
    assert.equal(result.diagnostic, 'resident preload: expected one explicit loopback host and port');
    assert.equal(result.server, undefined);
    assert.deepEqual(result.calls, []);
});
