// Run the shipped controller against deferred browser APIs without requesting a camera.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const {File} = require("node:buffer");
const test = require("node:test");

function deferred() {
    let resolve;
    const promise = new Promise(r => { resolve = r; });
    return {promise, resolve};
}
function field(props = {}) {
    return Object.assign({disabled: false, checked: false, value: "", focus() { this.focused = true; },
        reportValidity() { return true; }, addEventListener(key, fn) { this[key] = fn; }}, props);
}
function station(mode = "challenge", recording = false) {
    const inputs = {neutral: field({name: "neutral"}), response: field({name: "response"})};
    const form = {action: "/liveness/verify", elements: inputs, fields: {}, count: 0,
        append(el) { this.fields[el.name] = el.value; }, submit() { this.count++; }};
    const e = {preview: field({videoWidth: 1920, videoHeight: 1080, async play() {}}),
        name: field({value: "fixture"}), step: field(), cancel: field(), mode: field({value: mode}),
        trial: field({value: "genuine"}), timer: field(), status: field(), capture: form};
    if (recording) {
        e.opt_in = field({reportValidity() { return this.checked; }});
        e.source_unit = field({value: "3"});
    }
    const track = field({stops: 0, stop() { this.stops++; }});
    const stream = {getTracks: () => [track]};
    const calls = [], canvases = [], constraints = [];
    const io = {media: async () => stream, start: async () => ({ok: true, json: async () =>
        ({id: "one", gesture: "roll", direction: "left"})}),
        encode(cb) { cb(new Blob(["fixture"], {type: "image/png"})); },
        timer(cb) { cb(); }};
    const document = {getElementById(id) { return e[id]; }, createElement(tag) {
        if (tag === "input") return {remove() {}};
        assert.equal(tag, "canvas");
        const canvas = {getContext: () => ({drawImage(source, x, y) {
            assert.equal(source, e.preview); assert.deepEqual([x, y], [0, 0]);
        }}), toBlob(cb, type) { assert.equal(type, "image/png"); io.encode(cb); }};
        canvases.push(canvas);
        return canvas;
    }};
    class Transfer {
        constructor() { this.files = []; this.items = {add: file => this.files.push(file)}; }
    }
    const win = field();
    vm.runInNewContext(fs.readFileSync("statics/liveness.js", "utf8"), {document, window: win,
        navigator: {mediaDevices: {getUserMedia(options) { constraints.push(options); return io.media(); }}},
        async fetch(url, opts) {
            calls.push({url, opts});
            return url === "/liveness/start" ? io.start() : {ok: true};
        }, setTimeout: cb => io.timer(cb), FormData, File, AbortController, DataTransfer: Transfer});
    return {e, form, io, calls, canvases, constraints, track, stream, win};
}
for (const mode of ["photo", "challenge"]) {
    for (const recording of [false, true]) {
        test(mode + (recording ? " with consent" : " ordinary capture"), async () => {
            const {e, form, track, canvases, calls, constraints} = station(mode, recording);
            if (recording) {
                await e.step.click();
                assert.equal(constraints.length, 0);
                e.opt_in.checked = true;
            }
            await e.step.click();
            assert.equal(constraints[0].video.width.ideal, 1920);
            assert.equal(constraints[0].video.height.ideal, 1080);
            assert.equal(constraints[0].audio, false);
            await e.step.click();
            if (mode === "challenge") {
                assert.match(e.status.textContent, /left edge/);
                const data = calls[0].opts.body;
                assert.equal(data.get("neutral"), form.elements.neutral.files[0]);
                assert.equal(data.get("trial"), "genuine");
                if (recording) assert.deepEqual([data.get("opt_in"), data.get("source_unit")], ["yes", "3"]);
                await e.step.click();
            } else {
                assert.equal(form.action, "/verify");
                assert.equal(form.elements.neutral.name, "photo");
                assert.equal(form.fields.capture_mode, "camera");
                if (recording) assert.deepEqual([form.fields.opt_in, form.fields.source_unit], ["yes", "3"]);
            }
            await e.step.click();
            assert.equal(form.count, 1);
            assert.equal(track.stops, 1);
            assert.equal(canvases.length, mode === "photo" ? 1 : 2);
            for (const canvas of canvases) assert.deepEqual([canvas.width, canvas.height], [1920, 1080]);
        });
    }
}
test("cancel during permission and discard the late stream", async () => {
    const {e, io, stream, track, form} = station();
    const p = deferred(); io.media = () => p.promise;
    const click = e.step.click(); await e.step.click();
    e.cancel.click();
    p.resolve(stream); await click;
    assert.equal(track.stops, 1); assert.equal(form.count, 0);
    assert.equal(e.step.focused, true); assert.equal(e.step.disabled, false);
});
test("cancel a known challenge and retry with fresh consent", async () => {
    const {e, calls, track} = station("challenge", true);
    e.opt_in.checked = true;
    await e.step.click(); await e.step.click(); e.cancel.click();
    assert.equal(track.stops, 1);
    assert.equal(calls[1].url, "/liveness/cancel"); assert.equal(calls[1].opts.body.get("id"), "one");
    assert.equal(e.opt_in.checked, false);
    assert.equal(e.name.readOnly, false); assert.equal(e.mode.disabled, false);
    assert.equal(e.step.disabled, false); assert.equal(e.preview.hidden, true);
    e.opt_in.checked = true; await e.step.click();
    assert.match(e.step.textContent, /starting position/);
});
test("cancel in-flight start and ignore its late response", async () => {
    const {e, io, calls, form} = station();
    const p = deferred(); io.start = () => p.promise;
    await e.step.click();
    const click = e.step.click(); await new Promise(setImmediate);
    e.cancel.click(); assert.equal(calls[0].opts.signal.aborted, true);
    p.resolve({ok:true, json:async () => ({id:"late", direction:"right", gesture:"yaw"})}); await click;
    assert.equal(form.count, 0); assert.match(e.status.textContent, /canceled/);
});
test("late PNG encoding cannot complete canceled capture", async () => {
    const {e, io, form} = station("photo");
    let finish; io.encode = cb => { finish = cb; };
    await e.step.click(); const click = e.step.click(); e.cancel.click();
    finish(new Blob(["fixture"])); await click;
    assert.equal(form.count, 0); assert.equal(form.elements.neutral.files, undefined);
});
test("permission failure allows retry; zero-size preview stops camera", async () => {
    const {e, io, stream, track} = station();
    io.media = () => { throw new DOMException("", "NotAllowedError"); };
    await e.step.click(); assert.match(e.status.textContent, /permission denied/);
    io.media = async () => stream; await e.step.click(); e.preview.videoWidth = 0;
    await e.step.click(); assert.equal(track.stops, 1); assert.match(e.status.textContent, /no image/);
    assert.equal(e.name.readOnly, false);
});
test("oversize PNG and unavailable server both recover", async () => {
    const {e, io, track} = station();
    io.encode = cb => cb({size: 25 * 1024 * 1024});
    await e.step.click(); await e.step.click(); assert.match(e.status.textContent, /24 MiB/);
    io.encode = cb => cb(new Blob(["fixture"])); io.start = async () => ({ok: false});
    await e.step.click(); await e.step.click(); assert.equal(track.stops, 2);
    assert.match(e.status.textContent, /retry/); assert.equal(e.mode.disabled, false);
});
test("yaw gives anatomical direction and pagehide releases tracks", async () => {
    const {e, io, track, win} = station();
    io.start = async () => ({ok:true, json:async () => ({id:"yaw", direction:"right", gesture:"yaw"})});
    e.timer.checked = true;
    let ticks = 0; io.timer = cb => { ticks++; cb(); };
    await e.step.click(); await e.step.click();
    assert.equal(ticks, 3); assert.match(e.status.textContent, /your own right/);
    win.pagehide(); assert.equal(track.stops, 1); assert.equal(e.preview.hidden, true);
});
test("cancel during countdown leaves no capture", async () => {
    const {e, io, canvases, form} = station("photo");
    e.timer.checked = true;
    let tick; io.timer = cb => { tick = cb; };
    await e.step.click(); const click = e.step.click();
    e.cancel.click(); tick(); await click;
    assert.equal(canvases.length, 0); assert.equal(form.count, 0);
});
test("Escape cancels the pending prompt and disconnect prevents verification", async () => {
    const {e, win, calls, track, form} = station();
    await e.step.click(); await e.step.click();
    win.keydown({key: "Enter"});
    assert.equal(track.stops, 0);
    win.keydown({key: "Escape"});
    assert.equal(calls[1].url, "/liveness/cancel");
    assert.equal(track.stops, 1);
    assert.equal(e.step.focused, true);
    await e.step.click(); await e.step.click();
    track.ended();
    assert.equal(calls[3].url, "/liveness/cancel");
    assert.equal(form.count, 0);
    assert.equal(e.preview.hidden, true);
    assert.match(e.status.textContent, /disconnected/);
});
test("no camera, invalid alias and incomplete prompt produce actionable errors", async () => {
    const {e, io, form, track, stream} = station();
    io.media = () => { throw new DOMException("", "NotFoundError"); };
    await e.step.click();
    assert.match(e.status.textContent, /No camera/);
    io.media = async () => stream;
    io.start = async () => ({ok: false, headers: {get: () => "application/json"},
        json: async () => ({error: "name can only use letters and numbers"})});
    await e.step.click(); await e.step.click();
    assert.match(e.status.textContent, /letters and numbers/);
    io.start = async () => ({ok: true, json: async () => ({direction: "left"})});
    await e.step.click(); await e.step.click();
    assert.match(e.status.textContent, /incomplete/);
    assert.equal(track.stops, 2);
    assert.equal(form.count, 0);
});
test("leaving clears the alias and optional recording choice", async () => {
    const {e, win} = station();
    win.pagehide();
    assert.equal(e.name.value, "");
    assert.equal(e.trial.value, "");
});
test("cancellation cannot carry optional trial recording into a new login", async () => {
    const {e} = station();
    e.trial.value = "genuine";
    await e.step.click();
    e.cancel.click();
    assert.equal(e.trial.value, "");
});
test("an oversized negotiated frame stops before canvas allocation or upload", async () => {
    const {e, form, calls, track, canvases} = station();
    await e.step.click();
    e.preview.videoWidth = 7680;
    e.preview.videoHeight = 4320;
    await e.step.click();
    assert.match(e.status.textContent, /24 megapixels/);
    assert.equal(track.stops, 1);
    assert.equal(form.count + calls.length + canvases.length, 0);
    assert.equal(e.step.disabled, false);
});
test("a failed browser handoff cancels the issued prompt and permits a retry", async () => {
    const {e, form, calls, track} = station();
    await e.step.click(); await e.step.click();
    form.submit = () => { throw new TypeError(); };
    await e.step.click();
    assert.equal(calls[1].url, "/liveness/cancel");
    assert.equal(calls[1].opts.body.get("id"), "one");
    assert.equal(e.step.disabled, false);
    assert.equal(track.stops, 1);
    assert.equal(e.trial.value, "");
    assert.match(e.status.textContent, /retry/);
});
