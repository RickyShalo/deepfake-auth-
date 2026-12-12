"use strict";

// All coordinates refer to the unmirrored image. Only the verifier decides a login.
function poseTarget(mode, direction, start) {
    const side = direction === "left" ? -1 : 1;
    const base = start?.state === "ok" ? start : null;
    const roll = mode === "roll" ? (base?.roll ?? 0) + side * 18 : 0;
    // A turn to your own left moves your nose toward screen right.
    const turn = mode === "yaw" ? -side : mode === "enroll" ? direction : 0;
    return {mode, side, base, roll, turn};
}

function poseFeedback(pose, target, width, height) {
    const {base, side, mode, turn} = target;
    if (pose.state === "multiple") return ["Keep just one face in view"];
    if (pose.state !== "ok") return ["Fit your face inside the outline"];
    const span = pose.span * width / Math.min(width, height);
    if (span < .14) return ["Move a little closer"];
    if (span > .33) return ["Move a little farther back"];
    if (Math.abs(pose.x - .5) * width > .14 * Math.min(width, height) ||
        Math.abs(pose.y - .46) > .14) return ["Center your eyes on the dotted line"];

    if (mode === "roll" || mode === "yaw") {
        if (!base) return ["Match the outline, then capture manually"];
        if (mode === "roll") {
            if (Math.abs(base.roll) > 10) return ["Start looked tilted. Cancel and start upright."];
            const change = (pose.roll - base.roll) * side;
            const amount = "≈ " + Math.round(change) + "° / 18°";
            if (change < -3) return ["Tilt the other way", amount];
            if (change < 16) return ["Tilt a little farther", amount];
            return ["Hold there and capture", amount, true];
        }
        if (Math.abs(base.yaw) > .15) return ["Start looked turned. Cancel and face forward."];
        if ((pose.yaw - base.yaw) * turn < .29) return ["Turn a little farther"];
    } else {
        if (Math.abs(pose.roll) > 7) return ["Level your eyes with the dotted line"];
        if (turn && pose.yaw * turn < .09) return ["Turn your nose toward the guide"];
        if (!turn && Math.abs(pose.yaw) > .11) return ["Look straight at the camera"];
    }
    return ["Hold there and capture", "", true];
}

window.createPoseGuide = function (video) {
    const get = id => document.getElementById(id);
    const overlay = get("pose-overlay"), option = get("pose-enabled");
    if (!overlay || !option) return null;
    const map = get("pose-map"), eyes = get("pose-eyes"), bar = get("pose-readout");
    const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    let target, timer, request;
    option.parentElement.hidden = !local;

    function display(cue, value = "", aligned = false) {
        if (get("pose-cue").textContent !== cue) get("pose-cue").textContent = cue;
        get("pose-value").textContent = value;
        overlay.classList.toggle("aligned", aligned);
        bar.classList.toggle("aligned", aligned);
    }

    function pause() {
        clearTimeout(timer);
        request?.abort();
        request = null;
        eyes.setAttribute("visibility", "hidden");
        overlay.hidden = bar.hidden = true;
        canvas.width = canvas.height = 0;
    }

    // Sample only during explicit camera use. No audio, cookies, alias or full-size images.
    async function measure(source, signal) {
        const w = source.videoWidth || source.width, h = source.videoHeight || source.height;
        const scale = Math.min(1, 480 / Math.max(w, h));
        canvas.width = Math.round(w * scale);
        canvas.height = Math.round(h * scale);
        ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
        const body = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .86));
        if (!body || signal.aborted) return null;
        const response = await fetch("/camera/pose", {
            method: "POST", credentials: "omit", mode: "same-origin", redirect: "error",
            headers: {"X-Camera-Guide": "1"}, body, signal
        });
        if (response.status === 429) return {state: "busy"};
        if (!response.ok) return null;
        return response.json();
    }

    async function read(source) {
        const controller = new AbortController();
        request = controller;
        const timeout = setTimeout(() => controller.abort(), 1500);
        try {
            return await measure(source, controller.signal);
        } catch {
            return null;
        } finally {
            clearTimeout(timeout);
            if (request === controller) request = null;
        }
    }

    async function tick(current) {
        const w = video.videoWidth, h = video.videoHeight;
        if (!w || !h) return;
        map.setAttribute("viewBox", "0 0 " + w + " " + h);
        get("pose-frame").setAttribute("transform",
            "translate(" + w / 2 + " " + h * .46 + ") scale(" + Math.min(w, h) * .004 + ")");
        const pose = local ? await read(video) : null;
        if (current !== target || overlay.hidden) return;
        eyes.setAttribute("visibility", pose?.state === "ok" ? "visible" : "hidden");
        if (!pose) {
            display("Live tracking unavailable. Use the outline.");
            return;
        }
        if (pose.state === "ok") {
            eyes.setAttribute("transform", "translate(" + pose.x * w + " " + pose.y * h +
                ") rotate(" + pose.roll + ") scale(" + pose.span * w / 60 + ")");
        }
        if (pose.state === "busy") display("Finding your face…");
        else display(...poseFeedback(pose, current, w, h));
        timer = setTimeout(() => tick(current), 140);
    }

    function refresh() {
        pause();
        if (!target || !option.checked || document.hidden) return;
        target = {...target}; // Discard late replies from a previous capture or tab.
        overlay.hidden = bar.hidden = false;
        get("pose-head").style.transform = "rotate(" + target.roll + "deg)";
        get("pose-features").style.transform = "translateX(" + target.turn * 14 + "px)";
        get("pose-nose").setAttribute("d", "M0 9L" + target.turn * 9 + " 32H-5");
        display("Line up your eyes with the guide");
        tick(target);
    }

    option.addEventListener("change", refresh);
    document.addEventListener("visibilitychange", refresh);
    return {
        show(mode, direction = 0, start = null) {
            target = poseTarget(mode, direction, start);
            refresh();
        },
        stop() {
            target = null;
            pause();
        },
        // Anchor the target to the actual captured frame, never a previous preview.
        async anchor(frame) {
            this.stop();
            if (!local || !option.checked || document.hidden) return null;
            const pose = await read(frame);
            canvas.width = canvas.height = 0;
            return pose;
        }
    };
};
