// Browser-independent cancellation and privacy checks. No camera or participant data.
const {readFileSync} = require("node:fs");
const {File} = require("node:buffer");
const vm = require("node:vm");
const test = require("node:test");
const assert = require("node:assert/strict");

function setup() {
    const elements = {};
    const field = () => ({
        children: [], dataset: {}, parentElement: {}, files: [], addEventListener(name, fn) {
            const earlier = this[name];
            this[name] = e => { earlier?.(e); fn(e); };
        },
        replaceChildren(...items) { this.children = items; }, append(item) { this.children.push(item); },
        setAttribute() {}, removeAttribute() {}, focus() {}, click() { this.onclick(); }
    });
    const el = id => elements[id] ??= field();
    const form = el("enroll");
    form.id = "enroll";
    form.querySelector = () => el("enroll-submit");
    form.reset = () => {};
    el("photos").dataset.minimum = "3";
    const video = el("enroll-video");
    Object.assign(video, {videoWidth: 640, videoHeight: 480, play: async () => {}});
    const window = field(), document = field();
    const media = {};
    let save;
    Object.assign(document, {forms: [form], getElementById: el, createElement: tag => tag === "canvas" ?
        {getContext: () => ({drawImage() {}}), toBlob(callback) { save = callback; }} : field()});
    class Transfer {
        constructor() { this.files = []; this.items = {add: file => this.files.push(file)}; }
    }
    const track = {closed: false, stop() { this.closed = true; }};
    const stream = {getTracks: () => [track], getVideoTracks: () => [track]};
    const urls = new Set();
    vm.runInNewContext(readFileSync("statics/uploads.js", "utf8"), {
        document, window, navigator: {mediaDevices: media}, DataTransfer: Transfer, File,
        Image: class {}, URL: {createObjectURL(file) { urls.add(file); return file; }, revokeObjectURL(file) { urls.delete(file); }}
    });
    media.getUserMedia = async options => { assert.equal(options.audio, false); return stream; };
    function upload(...files) {
        const picker = el("choose-photos");
        picker.files = files;
        picker.onchange();
    }
    return {el, media, stream, track, window, document, urls, upload, finish: () => save(new Blob(["frame"]))};
}

test("permission denied leaves the upload option usable", async () => {
    const {el, media, upload} = setup();
    media.getUserMedia = async () => { throw new DOMException("denied", "NotAllowedError"); };
    await el("enroll-start").onclick();
    assert.equal(el("choose-photos").parentElement.hidden, false);
    assert.match(el("enroll-status").textContent, /denied/);
    upload(new File(["a"],"a.png"), new File(["b"],"b.png"));
    assert.ok(el("enroll-submit").disabled);
    upload(new File(["c"],"c.png"));
    assert.equal(el("photos").files.length, 3);
    assert.equal(el("enroll-submit").disabled, false);
});

test("Escape discards a late camera grant", async () => {
    const {el, window, media, stream, track} = setup();
    let grant;
    media.getUserMedia = () => new Promise(resolve => { grant = resolve; });
    const start = el("enroll-start").onclick();
    window.keydown({key: "Escape"});
    grant(stream);
    await start;
    assert.equal(track.closed, true);
    assert.equal(el("enroll-video").srcObject, null);
});

test("leaving the tab during PNG encoding discards that capture", async () => {
    const {el, document, track, finish} = setup();
    await el("enroll-start").onclick();
    const capture = el("enroll-capture").onclick();
    document.hidden = true;
    document.visibilitychange();
    finish();
    await capture;
    assert.ok(track.closed);
    assert.equal(el("photos").files.length, 0);
});

test("three photos stop the stream and leaving releases every preview", async () => {
    const {el, track, finish, window, urls} = setup();
    await el("enroll-start").onclick();
    for (let i = 0; i < 3; i++) {
        const capture = el("enroll-capture").onclick();
        finish();
        await capture;
    }
    assert.ok(track.closed);
    assert.equal(urls.size, 3);
    assert.equal(el("photos").files.length, 3);
    window.pagehide();
    assert.equal(urls.size, 0);
    assert.equal(el("photos").files.length, 0);
});
