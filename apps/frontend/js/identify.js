/* Identify an animal: choose a photo, a video or a sound and the analysis starts at once. Every upload is analysed
   again from the start, also when the same file was uploaded before. */
"use strict";

const IMAGE_TYPES = [".jpg", ".jpeg", ".png", ".webp"], AUDIO_TYPES = [".mp3", ".wav", ".m4a", ".ogg", ".oga"], MAX_PHOTOS = 6;
const extOf = f => "." + (f.name.split(".").pop() || "").toLowerCase();

/* fetch cannot report upload progress, so uploads use XMLHttpRequest */
function sendFiles(url, fd, onProgress) {
  const x = new XMLHttpRequest();
  const done = new Promise((ok, no) => {
    x.open("POST", url);
    x.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    x.onload = () => {
      let j = null; try { j = JSON.parse(x.responseText); } catch (e) { /* not json */ }
      const d = j && j.detail;
      if (x.status >= 200 && x.status < 300) ok(j);
      else no(new ApiError(x.status, d && d.issues ? `${d.file}: ${d.issues.join("; ")}` : typeof d === "string" ? d : x.statusText || "The upload did not finish."));
    };
    x.onerror = () => no(new ApiError(0, "ECHOES is not running. Start it, then reload this page."));
    x.onabort = () => no(new ApiError(-1, "cancelled"));
    x.send(fd);
  });
  return { done, cancel: () => x.abort() };
}

const Identify = { body: null, busy: false, seen: true };   // a running analysis stays when you visit another page

PAGES.lab = {
  title: "Identify", async render(root) {
    if (Identify.body && (Identify.busy || !Identify.seen)) { Identify.seen = !Identify.busy; root.append(Identify.body); return; }
    const body = Identify.body = h("div"); Identify.busy = false; Identify.seen = true;
    root.append(body);
    Place.find();
    const st = await API.get("/api/settings");
    identifyStart(body, st.settings, st.video_types);
  },
};

function identifyStart(body, S, videoTypes, problem) {
  let own = null;   // where it was recorded, when the user says so
  const input = h("input", { type: "file", id: "file-in", class: "visually-hidden", multiple: true, accept: [...videoTypes, ...IMAGE_TYPES, ...AUDIO_TYPES, "video/*", "image/*", "audio/*"].join(",") });
  const drop = h("label", { class: "dropzone", for: "file-in" }, h("span", { class: "icons" }, icon("photo"), icon("video"), icon("sound")), h("b", {}, "Drop a photo, video or sound here"),
    h("span", { class: "btn big" }, "Choose a file"), h("span", { class: "faint" }, `Up to ${MAX_PHOTOS} photos at once, or one video, or one sound. Up to ${S.upload_max_mb} MB each.`));
  const where = h("div");
  const drawWhere = () => where.replaceChildren(own ? h("div", { class: "where" }, icon("pin", "sm"), h("span", {}, "Recorded: ", h("b", {}, Place.name(own))), h("button", { class: "linkish", type: "button", onclick: () => { own = null; drawWhere(); } }, "Clear"))
    : Place.line("Location: ", () => h("button", { class: "linkish", type: "button", onclick: setOwn }, Place.here ? "Recorded somewhere else?" : "Set it on a map")));
  const setOwn = async () => {
    const p = await Place.pick({ title: "Where was it recorded?", hint: "This place is saved with your next upload.", start: own, askWhen: true, when: own ? own.when : "" });
    if (!p) return;
    try { own = Object.assign(p, { name: (await API.json("/api/place-name", { lat: p.lat, lon: p.lon })).name }); } catch (e) { own = p; }
    drawWhere();
  };
  drawWhere();
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files.length) take(e.dataTransfer.files); });
  input.onchange = () => { if (input.files.length) take(input.files); };
  const say = h("div", { role: "alert" });
  const fail = msg => say.replaceChildren(h("div", { class: "state error", style: { marginBottom: "20px" } }, msg));
  if (problem) fail(problem);
  body.replaceChildren(h("h1", {}, "Identify an animal"), h("p", { class: "lede" }, "Add a file and ECHOES starts at once."), say, input, drop, h("div", { class: "under-drop" }, where, h("span", {}, "People in pictures are blurred.")));

  function take(list) {
    const files = Array.from(list), is = t => files.filter(f => t.includes(extOf(f)));
    const vids = is(videoTypes), imgs = is(IMAGE_TYPES), auds = is(AUDIO_TYPES), other = files.filter(f => ![...videoTypes, ...IMAGE_TYPES, ...AUDIO_TYPES].includes(extOf(f)));
    const big = files.find(f => f.size > S.upload_max_mb * 2 ** 20);
    input.value = "";
    if (other.length) return fail(`${other[0].name} cannot be read. Use a photo (JPG, PNG, WebP), a video (MP4, MOV, WebM, AVI) or a sound (MP3, WAV, M4A, OGG).`);
    if (big) return fail(`${big.name} is ${fmtBytes(big.size)}. The limit is ${S.upload_max_mb} MB.`);
    if (vids.length && files.length > 1) return fail("Add one video at a time, without other files.");
    if (imgs.length > MAX_PHOTOS) return fail(`Add up to ${MAX_PHOTOS} photos at once.`);
    if (auds.length > 1) return fail("Add one sound at a time.");
    say.replaceChildren();
    run(vids[0] || null, imgs, auds[0] || null);
  }

  async function run(video, imgs, sound) {
    const again = msg => { Identify.busy = false; identifyStart(body, S, videoTypes, msg); };
    const next = () => h("button", { class: "btn", type: "button", onclick: () => { again(); body.closest("main")?.scrollTo?.(0, 0); window.scrollTo(0, 0); } }, "Identify another");
    const urls = [...(video ? [video] : []), ...imgs, ...(sound ? [sound] : [])].map(f => URL.createObjectURL(f)), kind = video ? "video" : imgs.length ? "photo" : "sound";
    const view = video ? h("video", { src: urls[0], controls: true, muted: true, preload: "metadata" }) : imgs.length ? h("div", { class: imgs.length > 1 ? "shots-row" : null }, imgs.map((f, i) => h("img", { src: urls[i], alt: "Your photo" })))
      : h("div", { class: "stack" }, h("div", { class: "pic-card" }, h("span", { class: "pic", style: { aspectRatio: "16 / 7" } }, h("span", { class: "nopic" }, icon("sound")))), h("audio", { controls: true, src: urls[0] }));
    const steps = h("div"), note = h("div", { class: "faint" });
    const cancel = h("button", { class: "btn ghost", type: "button" }, "Cancel");
    const simple = (up, looking) => steps.replaceChildren(h("ol", { class: "steps" },
      h("li", { class: up < 1 ? "processing" : "completed" }, h("span", { class: "dot", "aria-hidden": "true" }, up < 1 ? null : icon("check")), h("span", {}, up < 1 ? `Uploading, ${fmt.p(up)}` : "Uploaded")),
      h("li", { class: looking ? "processing" : null }, h("span", { class: "dot", "aria-hidden": "true" }), h("span", {}, kind === "sound" ? "Listening for animals" : "Finding, counting and naming the animals"))));
    simple(0, false);
    Identify.busy = true;
    body.replaceChildren(h("h1", {}, kind === "sound" ? "Listening to your sound" : `Looking at your ${kind}${imgs.length > 1 ? "s" : ""}`),
      h("div", { class: "working", style: { marginTop: "26px" } }, view, h("div", { class: "stack", role: "status" }, steps, note, h("div", {}, cancel))));
    window.scrollTo(0, 0);
    const fd = new FormData(), at = Place.forUpload(own), pre = video ? "" : "place_";
    if (video) fd.append("video", video, video.name);
    imgs.forEach(f => fd.append("images", f, f.name));
    if (sound) fd.append("audio", sound, sound.name);
    if (at.lat != null) { fd.append(video ? "lat" : "place_lat", at.lat); fd.append(video ? "lon" : "place_lon", at.lon); fd.append(`${pre}accuracy_m`, at.accuracy_m ?? ""); fd.append("place_source", at.place_source); }
    if (own && own.when && !video) fd.append("observed_at", new Date(own.when).toISOString());
    const sent = sendFiles(video ? "/api/videos" : "/api/observations", fd, p => simple(Math.min(p, 0.999), false));
    cancel.onclick = () => sent.cancel();
    const finish = view => { urls.forEach(u => URL.revokeObjectURL(u)); Identify.busy = false; Identify.seen = body.isConnected; body.replaceChildren(...[view].flat()); if (body.isConnected) window.scrollTo(0, 0); };
    let r;
    try { r = await sent.done; } catch (e) { again(e.status === -1 ? null : e.message); return; }
    cancel.remove(); simple(1, true);
    note.textContent = `${video ? "A video takes a minute or more. " : ""}You can open another page meanwhile. The result is also saved in History.`;
    try {
      if (video) {
        await API.post(`/api/visits/${r.id}/analyse`);
        const v = await pollVisit(r.id, x => steps.replaceChildren(renderSteps(x)));
        const retry = async s => { await API.json(`/api/visits/${r.id}/retry`, { steps: s }); location.hash = `#/history/${r.id}`; };
        finish(renderVisitResult(v, { actions: [next(), h("a", { class: "btn ghost", href: `#/history/${r.id}` }, "Open in History")], onRetry: retry }));
      } else {
        await pollJob(r.job_id);
        finish(await renderObservation(r.observation_id, { actions: [next(), h("a", { class: "btn ghost", href: `#/obs/${enc(r.observation_id)}` }, "Open in History")] }));
      }
    } catch (e) { finish([h("h1", {}, "The analysis did not finish"), errorBox(e), h("div", { style: { marginTop: "20px" } }, next())]); }
  }
}
