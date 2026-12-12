"use strict";
(() => {
    const el = id => document.getElementById(id);
    const video = document.querySelector("video");
    const step = 240, limit = 26;
    let active, replay, playTimer, expiry;

    function buttons(state) {
        el("consent").disabled = state !== "idle";
        el("consent").parentElement.hidden = state !== "idle";
        const progress = el("progress");
        if (progress) progress.hidden = state !== "recording";
        const current = state === "processing" ? 2 : ["ready", "recording"].includes(state) ? 1 : 0;
        Array.from(el("research-steps")?.children || []).forEach((item, i) => {
            if (i === current) item.setAttribute("aria-current", "step");
            else item.removeAttribute("aria-current");
        });
        el("start").hidden = state !== "idle";
        el("start").disabled = !el("consent").checked;
        el("capture").hidden = state !== "references";
        el("record").hidden = state !== "ready";
        el("stop").hidden = state !== "recording";
        el("cancel").hidden = el("cancel").disabled = state === "idle";
    }

    function post(path, id, body = "{}", signal) {
        return fetch("/observer/" + path, {
            method: "POST", cache: "no-store", signal, keepalive: path === "cancel",
            headers: {"Content-Type": "application/json", "X-Attempt": id || ""}, body
        });
    }

    function release() {
        video.srcObject?.getTracks().forEach(t => t.stop());
        video.srcObject = null;
        video.hidden = true;
    }

    function pause() {
        clearInterval(playTimer);
        playTimer = null;
        el("play").textContent = "Play";
    }

    function clear(message) {
        const a = active;
        active = replay = null;
        clearTimeout(expiry);
        pause();
        release();
        if (a) {
            clearTimeout(a.timer);
            a.abort.abort();
            a.refs.length = a.slots.length = 0;
            if (a.id) post("cancel", a.id).catch(() => {});
        }
        el("consent").checked = false;
        el("timeline").value = 0;
        el("timeline").max = 0;
        el("ticks").replaceChildren();
        for (const id of ["earlier","usable","current","clock","reason","expected","observed",
                          "score","retain","cut","alone","reset","sample","probability",
                          "cosine","simulated","difference"]) el(id).textContent = "";
        for (const id of ["spread","estimate","exact"]) el(id).removeAttribute("style");
        el("shots").selectedIndex = 0;
        el("details").open = el("quantum").open = false;
        el("experiment").hidden = el("replay").hidden = true;
        el("setup").hidden = false;
        el("status").textContent = message;
        if (el("progress")) el("progress").value = 0;
        buttons("idle");
    }

    async function start() {
        if (active || !el("consent").checked) return;
        const a = active = {refs: [], slots: [], abort: new AbortController()};
        buttons("starting");
        el("status").textContent = "Waiting for camera permission…";
        expiry = setTimeout(() => clear("Attempt timed out. Start again."), 60000);
        try {
            const response = await post("begin", "", "{}", a.abort.signal);
            const info = await response.json();
            if (a !== active) return;
            if (!response.ok) return clear(info.error);
            a.id = info.id;
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: false, video: {width: {ideal: 640}, height: {ideal: 480}}
            });
            if (a !== active) return stream.getTracks().forEach(t => t.stop());
            video.srcObject = stream;
            stream.getVideoTracks()[0].onended = () => {
                if (active === a && video.srcObject) clear("Camera disconnected. Start again.");
            };
            video.hidden = false;
            await video.play();
            if (a !== active) return;
            buttons("references");
            el("capture").textContent = "Take photo 1 of 3";
            el("status").textContent = "Face the camera · take picture 1 of 3.";
            el("capture").focus();
        } catch (error) {
            if (active === a) clear(error.name === "NotAllowedError" ?
                "Camera permission denied. Allow the camera and retry." :
                "Unable to start. Check camera access and the local server, then retry.");
        }
    }

    function snapshot() {
        if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
        const canvas = document.createElement("canvas");
        const scale = Math.min(1, 640 / video.videoWidth, 480 / video.videoHeight);
        canvas.width = Math.floor(video.videoWidth * scale);
        canvas.height = Math.floor(video.videoHeight * scale);
        try {
            canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
            return canvas.toDataURL("image/jpeg", .88);
        } finally {
            canvas.width = canvas.height = 0;
        }
    }

    function reference() {
        try {
            const frame = snapshot();
            if (!frame || active.refs.includes(frame)) {
                el("status").textContent = "Wait for a fresh view and shift slightly.";
                return;
            }
            active.refs.push(frame);
            if (active.refs.length === 3) {
                buttons("ready");
                el("status").textContent = "Three pictures taken. Start the recording with the reference person visible.";
                el("record").focus();
            } else {
                el("capture").textContent = "Take photo " + (active.refs.length + 1) + " of 3";
                el("status").textContent = "Shift slightly before the next photo.";
            }
        } catch { clear("Picture unavailable. Start again."); }
    }

    function record() {
        const a = active;
        buttons("recording");
        el("stop").focus();
        const origin = performance.now();
        function tick() {
            if (a !== active || a.sent) return;
            const ms = Math.floor(performance.now() - origin);
            const index = Math.floor(ms / step);
            // Do not fill a delayed timer with repeated reads of the latest frame.
            while (a.slots.length < Math.min(index, limit))
                a.slots.push({ms: a.slots.length * step, image: null});
            if (index >= limit) return stop();
            if (index === a.slots.length) {
                let image;
                try { image = snapshot(); } catch { return clear("Capture failed. Start again."); }
                a.slots.push({ms: image ? ms : index * step, image});
                const cue = index < 8 ? "Stay in view" : index < 15 ? "Step away" : "Return, switch or stay away";
                if (el("progress")) el("progress").value = index + 1;
                if (el("status").textContent !== cue) el("status").textContent = cue;
            }
            if (a.slots.length >= limit) return stop();
            a.timer = setTimeout(tick, Math.max(1, origin + a.slots.length * step - performance.now()));
        }
        tick();
    }

    async function stop() {
        const a = active;
        if (!a || a.sent) return;
        a.sent = true;
        clearTimeout(a.timer);
        clearTimeout(expiry);
        release();
        buttons("processing");
        el("cancel").focus();
        el("status").textContent = "Camera off · checking the recorded sequence…";
        expiry = setTimeout(() => clear("Processing timed out. Start again."), 23000);
        let rendering = false;
        try {
            const body = JSON.stringify({refs: a.refs, slots: a.slots});
            a.refs.length = a.slots.length = 0;
            if (body.length > 12 * 1024 * 1024) return clear("Sequence too large. Try a shorter recording.");
            const response = await post("replay", a.id, body, a.abort.signal);
            const result = await response.json();
            if (a !== active) return;
            if (!response.ok) return clear(result.error || "Observer unavailable. Check setup.");
            rendering = true;
            a.id = null;
            clear("Camera off.");
            replay = result;
            el("setup").hidden = true;
            el("replay").hidden = false;
            el("timeline").max = result.rows.length - 1;
            for (const row of result.rows) {
                const tick = document.createElement("span");
                tick.className = row.current == null ? "" : row.current ? "yes" : "no";
                tick.textContent = row.current == null ? "–" : row.current ? "✓" : "×";
                const index = el("ticks").childElementCount;
                tick.onclick = () => { pause(); show(index); };
                el("ticks").append(tick);
            }
            show(0);
            el("timeline").focus();
            expiry = setTimeout(() => clear("Replay cleared after two minutes."), 120000);
        } catch {
            if (a === active || rendering) clear("Observer unavailable. Check the station and try again.");
        }
    }

    const answers = v => v == null ? "Unavailable" : v ? "Match" : "No match";
    const position = v => v ? v.map(n => (100*n).toFixed(1) + "%").join(", ") : "—";
    const reasons = {ok:"One measured face", missing:"Gap · no picture", absent:"No face detected",
        ambiguous:"Multiple faces", duplicate:"Repeated observation", invalid:"Invalid measurement"};

    function show(index) {
        const row = replay.rows[index];
        el("timeline").value = index;
        if (el("prev")) el("prev").disabled = index === 0;
        if (el("next")) el("next").disabled = index === replay.rows.length - 1;
        el("play").disabled = replay.rows.length === 1;
        [...el("ticks").children].forEach((t,i) => t.classList.toggle("here", i === index));
        el("clock").textContent = (index+1) + " / " + replay.rows.length + " · " + (row.ms/1000).toFixed(2) + " s";
        el("reason").textContent = reasons[row.stage] || "Measurement failed";
        el("timeline").setAttribute("aria-valuetext", el("clock").textContent + " · " + el("reason").textContent);
        el("current").className = row.current == null ? "" : row.current ? "matched" : "different";
        el("earlier").textContent = row.earlier ? "Yes" : "No";
        el("usable").textContent = row.stage === "ok" ? "Yes" : "No";
        el("current").textContent = row.stage === "ok" ? answers(row.current) : "Withheld";
        for (const id of ["expected","observed"]) el(id).textContent = position(row[id]);
        for (const id of ["alone","reset"]) el(id).textContent = answers(row[id]);
        el("retain").textContent = row.retain == null ? "—" : (row.retain*100).toFixed(2) + "%";
        el("score").textContent = row.score == null ? "—" : row.score.toFixed(6);
        el("cut").textContent = replay.cut.toFixed(6);
        el("no-vector").hidden = !!row.quantum;
        el("experiment").hidden = !row.quantum;
        if (row.quantum) {
            const q = row.quantum;
            el("cosine").textContent = q.cosine.toFixed(7);
            el("simulated").textContent = q.simulated.toFixed(7);
            el("difference").textContent = q.difference.toExponential(2);
            el("probability").textContent = (100*q.p).toFixed(3) + "%";
            sample();
        }
    }

    function sample() {
        const q = replay?.rows[+el("timeline").value].quantum;
        if (!q) return;
        const n = +el("shots").value, se = q.se[n];
        let zeros = 0;
        for (let i=0; i<n; i++) if (Math.random() < q.p) zeros++;
        const estimate = 2 * zeros / n - 1;
        el("sample").textContent = zeros + " zeros in " + n + " shots · estimated cosine " +
            estimate.toFixed(4) + " · standard error " + se.toFixed(4);
        const left = Math.max(0, q.p - se/2);
        el("spread").style.left = 100*left + "%";
        el("spread").style.width = 100*(Math.min(1, q.p + se/2) - left) + "%";
        el("exact").style.left = 100*q.p + "%";
        el("estimate").style.left = 100*zeros/n + "%";
    }

    el("start").onclick = start;
    el("capture").onclick = reference;
    el("record").onclick = record;
    el("stop").onclick = stop;
    el("consent").onchange = () => buttons("idle");
    if (el("prev")) el("prev").onclick = () => { pause(); show(+el("timeline").value - 1); };
    if (el("next")) el("next").onclick = () => { pause(); show(+el("timeline").value + 1); };
    el("timeline").oninput = () => { pause(); show(+el("timeline").value); };
    el("shots").onchange = el("draw").onclick = () => { pause(); sample(); };
    el("play").onclick = () => {
        if (playTimer) return pause();
        if (+el("timeline").value === replay.rows.length-1) show(0);
        el("play").textContent = "Pause";
        playTimer = setInterval(() => {
            const next = +el("timeline").value + 1;
            if (next < replay.rows.length) show(next);
            if (next >= replay.rows.length-1) pause();
        }, 500);
    };
    el("cancel").onclick = el("clear").onclick = () => {
        clear("Cleared. Confirm consent to start again.");
        el("consent").focus();
    };
    document.addEventListener("keydown", e => { if (e.key === "Escape") el("cancel").onclick(); });
    document.addEventListener("visibilitychange", () => { if (document.hidden) clear("Cleared when hidden."); });
    window.addEventListener("pagehide", () => clear(""));
    clear("Confirm consent, then start the camera.");
})();
