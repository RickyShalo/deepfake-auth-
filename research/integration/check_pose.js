// Run actual guide logic with generated positions and a simulated browser. No camera.
const assert = require("node:assert/strict");
const test = require("node:test");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");

const script = readFileSync("statics/pose.js", "utf8");
const face = {state: "ok", x: .5, y: .46, span: .12, roll: 0, yaw: 0};
const geometry = {window: {}};
vm.runInNewContext(script, geometry);
const {poseTarget, poseFeedback} = geometry;
const cue = (target, measurements) => poseFeedback({...face, ...measurements}, target, 480, 270);

test("the reported 10.8° change still asks for more tilt in the requested direction", () => {
    const target = poseTarget("roll", "right", {...face, roll: -2.5312});
    assert.ok(Math.abs(target.roll - 15.4688) < .0001);
    assert.match(cue(target, {roll: 8.2715})[0], /farther/);
    assert.match(cue(target, {roll: -15})[0], /other way/);
    assert.ok(cue(target, {roll: target.roll})[2]);
    const left = poseTarget("roll", "left", {...face, roll: 4});
    assert.equal(left.roll, -14);
    assert.ok(cue(left, {roll: -14})[2]);
});

test("no ready cue without a good start or current observation", () => {
    const target = poseTarget("roll", "left", face);
    for (const state of ["missing","multiple"]) assert.ok(!cue(target, {state})[2]);
    for (const start of [null, {state:"missing"}, {...face, roll:12}]) {
        assert.ok(!cue(poseTarget("roll", "left", start), {roll:-20})[2]);
    }
    assert.match(cue(poseTarget("start"), {roll: 9})[0], /Level/);
    assert.match(cue(target, {span:.04})[0], /closer/);
    assert.match(cue(target, {span:.24})[0], /back/);
    assert.match(cue(target, {x:.1})[0], /Center/);
});

test("enrollment and unmirrored yaw use the subject's own left and right", () => {
    assert.ok(cue(poseTarget("enroll", 0), {})[2]);
    for (const turn of [1, -1]) {
        const photo = poseTarget("enroll", turn);
        assert.ok(!cue(photo, {yaw:0})[2]);
        assert.ok(cue(photo, {yaw:.15*turn})[2]);
        const yaw = poseTarget("yaw", turn > 0 ? "left" : "right", face);
        assert.ok(cue(yaw, {yaw:.32*turn})[2]);
        assert.ok(!cue(yaw, {yaw:-.32*turn})[2]);
    }
});

function setup(hostname="localhost") {
    const elements = {}, calls = [], draws = [];
    const get = id => elements[id] ??= {style:{}, parentElement:{}, checked:true,
        addEventListener(k, fn){ this[k] = fn; }, setAttribute(k,v){ this[k] = v; },
        classList:{toggle(k,v){ this[k] = v; }}};
    const document = get("document");
    document.getElementById = get;
    document.createElement = () => ({
        getContext: () => ({drawImage(...args) { draws.push(args); }}),
        toBlob(cb, type) { cb(new Blob(["fake"], {type})); }
    });
    const context = {document, location:{hostname}, window:{}, AbortController, clearTimeout, setTimeout,
        fetch: (path, options) => new Promise(resolve => {
            calls.push({path, options, finish: pose=>resolve({ok:true, json:async()=>pose})});
        })};
    vm.runInNewContext(script, context);
    const guide = context.window.createPoseGuide({videoWidth:1920,videoHeight:1080});
    return {guide, document, get, calls, draws};
}
const flush = () => new Promise(resolve => setImmediate(resolve));

test("opt-out, hidden tab, and remote origin suppress sampling", async () => {
    for (const hostname of ["localhost","example.org"]) {
        const {guide, document, get, calls} = setup(hostname);
        if (hostname === "localhost") get("pose-enabled").checked = false;
        guide.show("start");
        await flush();
        assert.equal(calls.length, 0);
        document.hidden = true;
        document.visibilitychange();
        assert.equal(get("pose-overlay").hidden, true);
        guide.stop();
    }
});

test("scaled preview is cookieless and releases stale readings on cancellation", async () => {
    const {guide, calls, get, draws} = setup();
    assert.equal(calls.length, 0);
    guide.show("start");
    await flush();
    assert.equal(calls[0].path, "/camera/pose");
    assert.equal(calls[0].options.credentials, "omit");
    assert.equal(calls[0].options.body.type, "image/jpeg");
    assert.deepEqual(draws[0].slice(1), [0,0,480,270]);
    guide.stop();
    assert.equal(calls[0].options.signal.aborted, true);
    calls[0].finish(face);
    await flush();
    assert.equal(get("pose-overlay").hidden, true);
    assert.equal(get("pose-eyes").visibility, "hidden");
});

test("target anchors to the captured image and follows new eye positions", async () => {
    const {guide, calls, get, draws} = setup();
    const frame = {width:1280, height:960};
    const measurement = guide.anchor(frame);
    await flush();
    assert.equal(draws[0][0], frame);
    calls[0].finish({...face,roll:-3});
    guide.show("roll","right",await measurement);
    await flush();
    calls[1].finish({...face, roll:15});
    await flush();
    assert.equal(get("pose-head").style.transform, "rotate(15deg)");
    assert.match(get("pose-eyes").transform, /translate\(960 .*rotate\(15\)/);
    assert.ok(get("pose-overlay").classList.aligned);
    guide.stop();
});
