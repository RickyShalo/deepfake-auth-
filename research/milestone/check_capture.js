// Exercise the normal camera client with a stub video source. No camera images leave the test.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const { File } = require("node:buffer");

async function check(mode, station) {
    const tracks = [{ stopped: false, stop() { this.stopped = true; } }];
    let constraints, canvas, request;
    const preview = { videoWidth: 1920, videoHeight: 1080, async play() {} };
    const form = { elements: { neutral: {}, response: {} }, fields: {}, append(el) { this.fields[el.name] = el.value; }, submit() { this.submitted = true; } };
    const button = { addEventListener(_, f) { this.click = f; } };
    const elements = { preview, capture: form, step: button, name: { value: "trial", reportValidity: () => true },
        trial: { value: "genuine" }, mode: { value: mode }, status: {} };
    if (station) {
        elements.opt_in = { checked: false, reportValidity() { return this.checked; } };
        elements.source_unit = { value: "3", reportValidity: () => true };
        elements.trial.reportValidity = () => true;
    }
    const document = {
        getElementById: id => elements[id],
        createElement(tag) {
            if (tag === "input") return {};
            assert.equal(tag, "canvas");
            canvas = {
                getContext: () => ({ drawImage(source, x, y) { assert.equal(source, preview); assert.equal(x+y, 0); } }),
                toBlob(cb, type) { assert.equal(type, "image/png"); cb(new Blob(["fixture"], { type })); }
            };
            return canvas;
        }
    };
    class Transfer {
        constructor() { this.files = []; this.items = { add: item => this.files.push(item) }; }
    }
    vm.runInNewContext(fs.readFileSync("statics/liveness.js", "utf8"), {
        document, Blob, File, DataTransfer: Transfer, FormData, window: { addEventListener() {} },
        navigator: { mediaDevices: { async getUserMedia(opts) { constraints = opts; return { getTracks: () => tracks }; } } },
        async fetch(url, opts) { request = opts.body; assert.equal(url, "/liveness/start"); return { ok: true, json: async () => ({direction: "left"}) }; }
    });
    if (station) {
        await button.click();
        assert.equal(constraints, undefined);
        elements.opt_in.checked = true;
    }
    await button.click();
    assert.equal(constraints.video.width.ideal, 1920);
    assert.equal(constraints.audio, false);
    await button.click();
    assert.equal(canvas.width, 1920);
    assert.equal(canvas.height, 1080);
    if (mode === "challenge") {
        assert.equal(request.get("trial"), "genuine");
        if (station) {
            assert.equal(request.get("opt_in"), "yes");
            assert.equal(request.get("source_unit"), "3");
        }
        assert.equal(request.get("neutral"), form.elements.neutral.files[0]);
        await button.click();
    } else {
        assert.equal(form.action, "/verify");
        assert.equal(form.fields.capture_mode, "camera");
        if (station) {
            assert.equal(form.fields.source_unit, "3");
            assert.equal(form.fields.opt_in, "yes");
        }
    }
    assert.ok(form.submitted && tracks[0].stopped);
}
(async () => { for (const station of [false, true]) { await check("photo", station); await check("challenge", station); } console.log("Both native PNG capture paths passed the mocked-browser checks."); })()
    .catch(err => { console.error(err); process.exitCode = 1; });
