"use strict";

// Keep the native multipart input as the only source of enrollment files.
const byId = id => document.getElementById(id);
const photos = byId("photos");
if (window.location?.hash === "#photo-login") byId("photo-login").open = true;
if (byId("enroll") && typeof DataTransfer === "function") enableEnrollment();

function enableEnrollment() {
    const picker = byId("choose-photos"), list = byId("photo-list");
    const video = byId("enroll-video"), start = byId("enroll-start");
    const take = byId("enroll-capture"), stop = byId("enroll-stop");
    const submit = byId("enroll-submit"), status = byId("enroll-status");
    const minimum = Number(photos.dataset.minimum);
    let generation = 0;
    const previews = [];
    try {
        photos.files = new DataTransfer().files;
    } catch {
        return; // The original file picker still works without these browser APIs.
    }
    const guide = window.createPoseGuide?.(video);

    function stopCamera() {
        generation++;
        guide?.stop();
        video.srcObject?.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        video.hidden = take.hidden = stop.hidden = true;
        start.hidden = picker.parentElement.hidden = false;
        take.disabled = false;
    }

    function update(files) {
        const transfer = new DataTransfer();
        for (const file of files) transfer.items.add(file);
        photos.files = transfer.files;
        const remaining = minimum - files.length;
        const ready = remaining <= 0;
        submit.disabled = !ready;
        byId("photo-count").textContent = files.length + " selected · " +
            (ready ? "Ready to enroll" : remaining + " more needed");
        byId("camera-state").textContent = ready ? "Photos ready" : "Camera off";
        take.textContent = "Take photo " + (files.length + 1);
        if (ready) stopCamera();
        start.hidden = ready || !stop.hidden;
        if (ready) status.textContent = "Check your photos, then select Enroll face.";
        else if (stop.hidden) status.textContent = "Take photos here or upload them from your device.";
        else if (!video.hidden && video.videoWidth) {
            const turn = [0, 1, -1][files.length] ?? 0;
            guide?.show("enroll", turn);
            status.textContent = turn ? "Turn slightly to your " + (turn > 0 ? "left" : "right") +
                ". Keep both eyes visible." : "Look straight at the camera.";
        }
        for (const url of previews) URL.revokeObjectURL(url);
        previews.length = 0;
        list.replaceChildren();
        for (let i = 0; i < Math.max(minimum, files.length); i++) {
            const slot = document.createElement("div");
            slot.textContent = String(i + 1);
            if (i < files.length) {
                const image = new Image();
                image.alt = "Photo " + (i + 1);
                image.src = URL.createObjectURL(files[i]);
                previews.push(image.src);
                image.onerror = () => { image.alt = "No preview"; };
                const remove = document.createElement("button");
                remove.type = "button";
                remove.textContent = "×";
                remove.setAttribute("aria-label", "Remove photo " + (i + 1));
                remove.onclick = () => {
                    update(files.filter((_, index) => index !== i));
                    (list.querySelectorAll("button")[i] || list.querySelector("button") || start).focus();
                };
                slot.replaceChildren(image, remove);
            }
            list.append(slot);
        }
    }

    function add(incoming) {
        const files = [...photos.files, ...incoming];
        if (files.length > 32) {
            status.textContent = "Choose up to 32 photos in total.";
            return;
        }
        if (files.reduce((total, file) => total + file.size, 0) > 50 * 1024 * 1024) {
            status.textContent = "Choose smaller photos, up to 50 MB in total.";
            return;
        }
        update(files);
        if (!submit.disabled) (byId("enroll-name").value ? submit : byId("enroll-name")).focus();
    }

    picker.onchange = () => {
        if (picker.files.length) add(picker.files);
        picker.value = "";
    };
    start.onclick = async () => {
        const attempt = ++generation;
        start.hidden = picker.parentElement.hidden = true;
        stop.hidden = false;
        status.textContent = "Allow camera access in your browser.";
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: {facingMode: "user", width: {ideal: 1280}, height: {ideal: 960}}, audio: false
            });
            if (attempt !== generation) return stream.getTracks().forEach(track => track.stop());
            video.srcObject = stream;
            stream.getVideoTracks()[0].onended = () => {
                if (attempt !== generation) return;
                stopCamera();
                status.textContent = "Camera disconnected. Reconnect it or upload photos.";
            };
            video.hidden = false;
            await video.play();
            if (attempt !== generation) return;
            update([...photos.files]);
            take.hidden = false;
            take.focus();
        } catch (error) {
            if (attempt !== generation) return;
            stopCamera();
            status.textContent = error.name === "NotAllowedError" ?
                "Camera access denied. Allow it in your browser or upload photos." :
                "Camera unavailable. Check your device or upload photos.";
            start.focus();
        }
    };
    take.onclick = async () => {
        const attempt = generation;
        take.disabled = true;
        try {
            const canvas = document.createElement("canvas");
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            if (!canvas.width || canvas.width * canvas.height > 24000000) throw Error();
            canvas.getContext("2d").drawImage(video, 0, 0);
            const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
            if (attempt !== generation) return;
            if (!blob) throw Error();
            add([new File([blob], "capture.png", {type: "image/png"})]);
        } catch {
            if (attempt === generation) status.textContent = "Couldn’t take a photo. Try again or stop and upload.";
        } finally {
            if (attempt === generation) take.disabled = false;
        }
    };
    stop.onclick = () => {
        stopCamera();
        update([...photos.files]);
        start.focus();
    };
    window.addEventListener("keydown", e => {
        if (e.key === "Escape" && !stop.hidden) stop.click();
    });
    document.addEventListener("visibilitychange", () => {
        if (document.hidden && !stop.hidden) stop.click();
    });
    window.addEventListener("pagehide", () => {
        stopCamera();
        update([]);
    });
    // Enable camera capture only when we can submit it through the native file field.
    photos.hidden = byId("original-label").hidden = true;
    photos.required = false;
    byId("photo-actions").hidden = list.hidden = false;
    update([]);
}

for (const form of document.forms) {
    const button = form.querySelector("button[data-busy]");
    const label = button.textContent;
    form.addEventListener("submit", event => {
        if (button.disabled) {
            event.preventDefault();
            return;
        }
        button.disabled = true;
        button.setAttribute("aria-busy", "true");
        button.textContent = button.dataset.busy;
    });
    window.addEventListener("pageshow", () => {
        button.disabled = form.id === "enroll" && photos.hidden && photos.files.length < Number(photos.dataset.minimum);
        button.removeAttribute("aria-busy");
        button.textContent = label;
    });
    window.addEventListener("pagehide", () => form.reset());
}
