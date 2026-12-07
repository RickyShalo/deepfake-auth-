const preview = document.getElementById("preview");
const statusText = document.getElementById("status");
const button = document.getElementById("step");
const nameInput = document.getElementById("name");
const form = document.getElementById("capture");
const mode = document.getElementById("mode");
const trial = document.getElementById("trial");
const optIn = document.getElementById("opt_in");
const sourceUnit = document.getElementById("source_unit");
let stage = "start";

function stopCamera() {
    if (preview.srcObject) {
        preview.srcObject.getTracks().forEach(track => track.stop());
        preview.srcObject = null;
    }
}

async function captureFrame(field) {
    const canvas = document.createElement("canvas");
    canvas.width = preview.videoWidth;
    canvas.height = preview.videoHeight;
    if (!canvas.width || !canvas.height) throw new Error("Camera is still starting. Try again.");
    canvas.getContext("2d").drawImage(preview, 0, 0);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Camera capture failed. Try again.");
    if (blob.size > 24 * 1024 * 1024) throw new Error("Capture exceeds the 24 MiB frame limit. Choose a lower camera resolution.");
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], field + ".png", {type: "image/png"}));
    form.elements[field].files = transfer.files;
}

window.addEventListener("pagehide", stopCamera);
button.addEventListener("click", async () => {
    button.disabled = true;
    try {
        if (stage === "start") {
            if (!nameInput.reportValidity()) return;
            if (optIn && ![trial, sourceUnit, optIn].every(field => field.reportValidity())) return;
            if (!navigator.mediaDevices) throw new Error("Open the app on localhost or HTTPS to use the camera.");
            preview.srcObject = await navigator.mediaDevices.getUserMedia({
                video: {facingMode: "user", width: {ideal: 1920}, height: {ideal: 1080}}, audio: false
            });
            preview.hidden = false;
            await preview.play();
            nameInput.readOnly = true;
            mode.disabled = trial.disabled = true;
            if (optIn) optIn.disabled = sourceUnit.disabled = true;
            stage = "neutral";
            statusText.textContent = `Camera ${preview.videoWidth} × ${preview.videoHeight}. Face forward with your head upright.`;
            button.textContent = mode.value === "photo" ? "Capture and verify" : "Capture starting position";
        } else if (stage === "neutral") {
            await captureFrame("neutral");
            const fields = [["name", nameInput.value], ["trial", trial.value], ["capture_mode", "camera"]];
            if (optIn) fields.push(["source_unit", sourceUnit.value], ["opt_in", optIn.checked ? "yes" : ""]);
            if (mode.value === "photo") {
                form.action = "/verify";
                form.elements.neutral.name = "photo";
                for (const [key, value] of fields) {
                    const input = document.createElement("input");
                    input.type = "hidden"; input.name = key; input.value = value;
                    form.append(input);
                }
                stopCamera();
                form.submit();
                return;
            }
            const start = new FormData();
            for (const [key, value] of fields) start.append(key, value);
            start.append("neutral", form.elements.neutral.files[0]);
            const reply = await fetch("/liveness/start", {
                method: "POST", body: start
            });
            const data = await reply.json();
            if (!reply.ok) throw new Error(data.error || "Could not start challenge.");
            stage = "response";
            statusText.textContent = "Tilt the top of your head toward the " + data.direction +
                " edge of this preview. Capture within 45 seconds.";
            button.textContent = "Capture and verify";
        } else {
            await captureFrame("response");
            stopCamera();
            form.submit();
        }
    } catch (error) {
        stopCamera();
        preview.hidden = true;
        nameInput.readOnly = false;
        mode.disabled = trial.disabled = false;
        if (optIn) optIn.disabled = sourceUnit.disabled = false;
        stage = "start";
        statusText.textContent = error.message;
        button.textContent = "Restart camera";
    } finally {
        button.disabled = false;
    }
});
