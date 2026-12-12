// On-the-spot enrollment: capture photos from the webcam into the normal enrollment form.
(() => {
    const input = document.getElementById("photos");
    const start = document.getElementById("enroll-camera");
    const snap = document.getElementById("enroll-snap");
    const stop = document.getElementById("enroll-stop");
    const video = document.getElementById("enroll-preview");
    const status = document.getElementById("enroll-status");
    const thumbs = document.getElementById("enroll-thumbs");
    if (!input || !start) return;
    const minimum = Number(input.dataset.min || 3);
    let captured = [];

    function show() {
        const transfer = new DataTransfer();
        captured.forEach(file => transfer.items.add(file));
        input.files = transfer.files;
        thumbs.replaceChildren(...captured.map(file => {
            const img = document.createElement("img");
            img.src = URL.createObjectURL(file);
            img.alt = file.name;
            return img;
        }));
        const left = Math.max(0, minimum - captured.length);
        status.textContent = captured.length === 0 ? "" : left > 0
            ? `${captured.length} captured. Change your angle or expression slightly and capture ${left} more.`
            : `${captured.length} captured. Capture more or press Enroll.`;
        snap.textContent = `Capture photo ${captured.length + 1}`;
    }

    function release() {
        if (video.srcObject) video.srcObject.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        video.hidden = snap.hidden = stop.hidden = true;
        start.hidden = false;
    }

    start.addEventListener("click", async () => {
        if (!navigator.mediaDevices?.getUserMedia) {
            status.textContent = "Open this app on localhost or HTTPS to use the camera.";
            return;
        }
        try {
            video.srcObject = await navigator.mediaDevices.getUserMedia({
                video: {facingMode: "user", width: {ideal: 1920}, height: {ideal: 1080}}, audio: false});
            await video.play();
        } catch (error) {
            release();
            status.textContent = error.name === "NotAllowedError"
                ? "Camera permission denied. Allow camera access or choose photo files." : error.message;
            return;
        }
        captured = [];
        show();
        video.hidden = snap.hidden = stop.hidden = false;
        start.hidden = true;
        status.textContent = `Face the camera and capture ${minimum} photos, moving slightly between them.`;
    });

    snap.addEventListener("click", async () => {
        if (!video.videoWidth) return;
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0);
        const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
        if (!blob) { status.textContent = "Could not capture a frame. Try again."; return; }
        captured.push(new File([blob], `camera-${captured.length + 1}.png`, {type: "image/png"}));
        show();
    });

    stop.addEventListener("click", release);
    input.addEventListener("change", () => { if (input.files.length && !video.srcObject) captured = []; });
    input.form.addEventListener("submit", release);
    window.addEventListener("pagehide", release);
})();
