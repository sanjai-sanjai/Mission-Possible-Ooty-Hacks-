/* Tab 10: Alerts - choose dangerous species, alarm controls, alert list (newest first). */
"use strict";

PAGES.alerts = {
  title: "Alerts",
  async render(root) {
    root.append(h("h1", {}, "Alerts"),
      h("p", { class: "lede" }, "Mark the species that should raise an alarm. When the live camera names a marked species, an alarm sounds at once and a banner appears on every tab " +
        "(one alarm per visit). Uploaded videos never sound the alarm; their History folder shows a danger badge instead. " +
        "Only species the trained models can name can be marked: animals outside the models' label sets cannot be detected, so they cannot raise an alarm."));
    const top = h("div", { class: "grid g2" }), listBox = h("div");
    root.append(top, listBox);

    /* alarm controls */
    const vol = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: Alarm.volume, "aria-label": "Alarm volume" });
    vol.oninput = () => Alarm.setVolume(Number(vol.value));
    const mute = h("button", { class: "btn ghost", type: "button", "aria-pressed": String(Alarm.muted) }, Alarm.muted ? "Unmute alarm" : "Mute alarm");
    mute.onclick = () => { Alarm.muted = !Alarm.muted; Alarm.saveLocal(); if (Alarm.muted) Alarm.stop(); mute.textContent = Alarm.muted ? "Unmute alarm" : "Mute alarm"; mute.setAttribute("aria-pressed", String(Alarm.muted)); };
    const saveDefault = h("button", { class: "btn small ghost", type: "button" }, "Save as default for this site");
    saveDefault.onclick = async () => {
      try { await API.json("/api/settings", { alarm_volume: Number(vol.value), alarm_muted: Alarm.muted }, "PUT"); toast("Alarm defaults saved"); }
      catch (e) { toast(e.status === 403 || e.status === 401 ? "Saving defaults needs a researcher key" : e.message, true); }
    };
    top.append(card("Alarm", h("div", { class: "stack" },
      h("div", { class: "row" }, h("button", { class: "btn", type: "button", onclick: () => Alarm.test() }, "Test alarm"),
        h("button", { class: "btn ghost", type: "button", onclick: () => Alarm.stop() }, "Stop sound"), mute),
      h("label", {}, "Volume", vol),
      Alarm.needsSoundPermission() ? h("div", { class: "note" }, "Browsers block sound until you interact with the page. Press ", h("b", {}, "Test alarm"), " once to allow the alarm to play.") : null,
      h("div", { class: "row between" }, h("span", { class: "faint" }, "Volume and mute are remembered in this browser."), saveDefault))));

    /* dangerous species picker */
    const pickBox = h("div");
    top.append(card("Dangerous species", pickBox));
    section(pickBox, async () => {
      const d = await API.get("/api/supported-species");
      const chosen = new Set(d.dangerous);
      const search = h("input", { type: "search", placeholder: "Search the supported species…", "aria-label": "Search supported species" });
      const ul = h("div", { class: "picker", role: "group", "aria-label": "Supported species" });
      const saveBtn = h("button", { class: "btn small", type: "button" }, "Save dangerous species");
      const count = h("span", { class: "faint" });
      const drawList = () => {
        const ql = search.value.trim().toLowerCase();
        const rows = d.items.filter(s => !ql || (s.common || "").toLowerCase().includes(ql) || (s.species || "").toLowerCase().includes(ql));
        ul.replaceChildren(...rows.map(s => {
          const cb = h("input", { type: "checkbox", checked: chosen.has(s.taxon_id) || null, onchange: e => { e.target.checked ? chosen.add(s.taxon_id) : chosen.delete(s.taxon_id); count.textContent = `${chosen.size} marked`; } });
          return h("label", { class: "pick" }, cb, h("span", {}, h("b", {}, s.common || s.species), " ", h("i", { class: "faint" }, s.species)),
            h("span", { class: "faint" }, [s.image ? "image" : null, s.audio ? "sound" : null].filter(Boolean).join(" + ")));
        }));
        if (!rows.length) ul.append(h("div", { class: "faint" }, "No supported species match."));
      };
      search.addEventListener("input", drawList);
      saveBtn.onclick = async () => {
        try { await API.json("/api/settings", { dangerous_taxa: [...chosen] }, "PUT"); toast("Dangerous species saved"); }
        catch (e) { toast(e.status === 403 || e.status === 401 ? "Saving needs a researcher key" : e.message, true); }
      };
      count.textContent = `${chosen.size} marked`;
      drawList();
      return h("div", { class: "stack" }, search, ul, h("div", { class: "row between" }, h("span", { class: "faint" }, `List from: ${d.source}`), h("div", { class: "row" }, count, saveBtn)));
    });

    /* alert list */
    const load = () => section(listBox, async () => {
      const d = await API.get("/api/alerts?limit=200");
      const head = h("div", { class: "row between" }, h("h2", {}, `Alerts (${d.unread} unread)`),
        d.unread ? h("button", { class: "btn small ghost", type: "button", onclick: async () => { try { await API.post("/api/alerts/read-all"); Alarm.poll(false); load(); } catch (e) { toast(e.status === 403 ? "Needs a researcher key" : e.message, true); } } }, "Mark all read") : null);
      if (!d.items.length) return [head, empty("No alerts yet.", "Alerts appear here when the live camera detects a species marked dangerous.")];
      return [head, h("div", { class: "alerts" }, d.items.map(a => h("div", { class: "alert-row" + (a.read ? "" : " unread") + (a.acknowledged ? " acked" : "") },
        a.screenshot ? h("img", { src: a.screenshot, alt: "", loading: "lazy", onerror: e => e.target.remove() }) : h("div", { class: "noimg" }, "—"),
        h("div", { class: "stack" }, h("div", { class: "row" }, h("b", {}, a.common || a.species || "Unknown"), a.species && a.common ? h("i", { class: "faint" }, a.species) : null,
          !a.read ? h("span", { class: "chip warn" }, "new") : null, a.acknowledged ? h("span", { class: "chip ok" }, "acknowledged") : null),
          h("div", { class: "small muted" }, `${fmt.dt(a.created)} · confidence ${conf(a.confidence)}`),
          h("a", { href: `#/history/${a.visit_id}`, class: "small" }, "Open History folder →")),
        h("div", { class: "row" },
          !a.read ? h("button", { class: "btn small ghost", type: "button", onclick: async () => { try { await API.post(`/api/alerts/${a.id}/read`); Alarm.poll(false); load(); } catch (e) { toast(e.message, true); } } }, "Mark read") : null,
          !a.acknowledged ? h("button", { class: "btn small", type: "button", onclick: () => Alarm.acknowledge(a).then(load) }, "Acknowledge") : null))))];
    }, "Loading alerts…");
    load();
    const t = setInterval(() => { if (location.hash === "#/alerts") load(); }, 15000);
    root._cleanup = () => clearInterval(t);
  },
};
