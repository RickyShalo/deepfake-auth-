const element = id => document.getElementById(id);
const preview = element("preview"), statusText = element("status"), step = element("step");
const cancel = element("cancel"), nameInput = element("name"), mode = element("mode");
const trial = element("trial"), optIn = element("opt_in"), sourceUnit = element("source_unit");
const timer = element("timer"), form = element("capture");
const neutral = form.elements.neutral, response = form.elements.response, liveAction = form.action;
const poseGuide = window.createPoseGuide?.(preview);
let stage = "start", generation = 0, challengeId = null, startRequest = null;
let addedFields = [];

function showStep(index, direction = "") {
    const guide = element("login-guide");
    if (!guide) return;
    guide.hidden = mode.value === "photo";
    [...guide.children].forEach((item, i) => {
        if (i === index) item.setAttribute("aria-current", "step");
        else item.removeAttribute("aria-current");
    });
    element("screen").dataset.direction = direction;
}

function initialStatus() {
    showStep(0);
    statusText.textContent = mode.value === "photo"
        ? "Single-frame test. The camera will capture one photo without a liveness challenge."
        : "Use even lighting and keep the camera still.";
}

function releaseCamera() {
    poseGuide?.stop();
    if (preview.srcObject) preview.srcObject.getTracks().forEach(track => track.stop());
    preview.srcObject = null;
    preview.hidden = true;
}

function lockSettings(locked) {
    nameInput.readOnly = locked;
    for (const field of [mode, trial, optIn, sourceUnit, timer]) if (field) field.disabled = locked;
}

function reset(message) {
    generation++;
    if (startRequest) startRequest.abort();
    startRequest = null;
    if (challengeId) {
        const data = new FormData();
        data.append("id", challengeId);
        fetch("/liveness/cancel", {method: "POST", body: data, keepalive: true}).catch(() => {});
    }
    challengeId = null;
    releaseCamera();
    neutral.value = response.value = "";
    neutral.name = "neutral";
    form.action = liveAction;
    addedFields.forEach(field => field.remove());
    addedFields = [];
    lockSettings(false);
    if (optIn) optIn.checked = false;
    else trial.value = "";
    stage = "start";
    showStep(0);
    cancel.hidden = true;
    step.disabled = false;
    step.textContent = "Restart camera";
    statusText.textContent = message;
}

async function captureFile(field, attempt) {
    if (timer.checked) {
        for (let seconds = 3; seconds > 0; seconds--) {
            if (attempt !== generation) return;
            statusText.textContent = "Hold your pose. Capturing in " + seconds + "…";
            await new Promise(resolve => setTimeout(resolve, 1000));
        }
    }
    if (attempt !== generation) return;
    if (preview.videoWidth * preview.videoHeight > 24000000) {
        throw new Error("Frame exceeds 24 megapixels. Choose a lower camera resolution and retry.");
    }
    const canvas = document.createElement("canvas");
    canvas.width = preview.videoWidth;
    canvas.height = preview.videoHeight;
    if (!canvas.width || !canvas.height) throw new Error("Camera has no image yet. Restart and wait for the preview.");
    canvas.getContext("2d").drawImage(preview, 0, 0);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (attempt !== generation) return;
    if (!blob) throw new Error("Could not capture a frame. Restart camera.");
    if (blob.size > 24 * 1024 * 1024) throw new Error("Frame exceeds 24 MiB. Choose a lower camera resolution and retry.");
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], field.name + ".png", {type: "image/png"}));
    field.files = transfer.files;
    if (field === neutral && mode.value === "challenge") return poseGuide?.anchor(canvas);
}

function submit() {
    stage = "submitting";
    showStep(-1);
    releaseCamera();
    cancel.hidden = true;
    statusText.textContent = "Capture complete. Verifying…";
    form.submit();
    challengeId = null;  // Only a successful handoff can consume the prompt.
}

function cancelCapture() {
    reset("Camera canceled. Start again when ready.");
    step.focus();
}

mode.addEventListener("change", initialStatus);
initialStatus();
cancel.addEventListener("click", cancelCapture);
window.addEventListener("keydown", event => {
    if (event.key === "Escape" && !cancel.hidden) cancelCapture();
});
window.addEventListener("pagehide", () => {
    reset("Camera stopped. Restart when ready.");
    nameInput.value = "";
});
step.addEventListener("click", async () => {
    if (step.disabled || stage === "submitting") return;
    const attempt = generation;
    step.disabled = true;
    try {
        if (stage === "start") {
            if (!nameInput.reportValidity()) return;
            if (optIn && ![trial, sourceUnit, optIn].every(field => field.reportValidity())) return;
            if (!navigator.mediaDevices?.getUserMedia) throw new Error("Open this app on localhost or HTTPS to use the camera.");
            lockSettings(true);
            cancel.hidden = false;
            statusText.textContent = "Waiting for camera permission and preview…";
            const stream = await navigator.mediaDevices.getUserMedia({
                video: {facingMode: "user", width: {ideal: 1920}, height: {ideal: 1080}}, audio: false
            });
            if (attempt !== generation) { stream.getTracks().forEach(track => track.stop()); return; }
            preview.srcObject = stream;
            for (const track of stream.getTracks()) {
                track.addEventListener("ended", () => {
                    if (preview.srcObject === stream) {
                        reset("Camera disconnected. Check your device and restart the camera.");
                        step.focus();
                    }
                });
            }
            preview.hidden = false;
            await preview.play();
            if (attempt !== generation) return;
            stage = "neutral";
            showStep(1);
            poseGuide?.show("start");
            statusText.textContent = "Face forward with your head upright." +
                (mode.value === "photo" ? " Photo test only." : "");
            step.textContent = mode.value === "photo" ? "Capture and verify" : "Capture starting position";
            return;
        }
        if (stage === "response") {
            await captureFile(response, attempt);
            if (attempt === generation) submit();
            return;
        }
        const startPose = await captureFile(neutral, attempt);
        if (attempt !== generation) return;
        const fields = [["name", nameInput.value], ["trial", trial.value], ["capture_mode", "camera"]];
        if (optIn) fields.push(["source_unit", sourceUnit.value], ["opt_in", optIn.checked ? "yes" : ""]);
        if (mode.value === "photo") {
            form.action = "/verify";
            neutral.name = "photo";
            for (const [key, value] of fields) {
                const field = document.createElement("input");
                field.type = "hidden"; field.name = key; field.value = value;
                form.append(field);
                addedFields.push(field);
            }
            submit();
            return;
        }
        const data = new FormData();
        for (const [key, value] of fields) data.append(key, value);
        data.append("neutral", neutral.files[0]);
        startRequest = new AbortController();
        statusText.textContent = "Starting frame captured. Requesting your prompt…";
        const reply = await fetch("/liveness/start", {method: "POST", body: data, signal: startRequest.signal});
        if (!reply.ok) {
            const problem = reply.headers?.get("content-type")?.includes("application/json") ? await reply.json() : null;
            throw new Error(problem?.error || "Could not start the challenge. Check the recording fields and retry.");
        }
        const prompt = await reply.json();
        if (attempt !== generation) return;
        if (!prompt.id || !["roll", "yaw"].includes(prompt.gesture) || !["left", "right"].includes(prompt.direction)) {
            throw new Error("The camera prompt is incomplete. Restart the camera.");
        }
        challengeId = prompt.id;
        startRequest = null;
        stage = "response";
        showStep(2, prompt.gesture === "roll" ? prompt.direction : "");
        poseGuide?.show(prompt.gesture, prompt.direction, startPose);
        statusText.textContent = (prompt.gesture === "yaw"
            ? "Turn your head to your own " + prompt.direction
            : "Tilt toward the " + prompt.direction + " edge of the preview. Aim for 18° of change (12° minimum)") +
            ". Capture within 45 seconds.";
        step.textContent = "Capture and verify";
    } catch (error) {
        if (attempt === generation) {
            const messages = {
                NotAllowedError: "Camera permission denied. Allow camera access and retry.",
                NotFoundError: "No camera found. Connect a camera and retry.",
                NotReadableError: "Camera inaccessible. Close other camera apps and retry.",
                TypeError: "Capture interrupted. Check the server and browser, then retry."
            };
            reset(messages[error.name] || error.message);
            step.focus();
        }
    } finally {
        if (attempt === generation && stage !== "submitting") {
            step.disabled = false;
            // Disabling the capture button can drop keyboard focus while waiting.
            if (document.activeElement === document.body) step.focus();
        }
    }
});
