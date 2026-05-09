import { app } from "../../scripts/app.js";

// Nodes that accept a media_path and should get drag-and-drop + timeline
const MEDIA_NODES = [
    "SupaVoiceWavToAudio",
    "SupaVoiceVideoLoader",
    "SupaVoiceMediaAudioTrim",
];

// Which widgets control start/end for each node
const TIMELINE_CFG = {
    SupaVoiceWavToAudio:      { start: "start_seconds", duration: "duration_seconds" },
    SupaVoiceMediaAudioTrim:  { start: "start_seconds", duration: "duration_seconds" },
    SupaVoiceVideoLoader:     { start: "start_seconds", end: "end_seconds", duration: "duration_seconds" },
};

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmt(s) {
    s = Math.max(0, s);
    if (s < 60) return s.toFixed(2) + "s";
    const m = Math.floor(s / 60);
    return m + ":" + String(Math.round(s % 60)).padStart(2, "0");
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

async function probeFileDuration(path) {
    try {
        const r = await fetch("/supavoice/probe_duration?path=" + encodeURIComponent(path));
        const d = await r.json();
        return d.duration ?? 0;
    } catch { return 0; }
}

async function uploadAudioFile(file) {
    const fd = new FormData();
    fd.append("file", file, file.name);
    const r = await fetch("/supavoice/upload_audio", { method: "POST", body: fd });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    return d.path;
}

// ── Drag-and-drop ─────────────────────────────────────────────────────────────

const AUDIO_EXTS = new Set(["wav","mp3","mp4","flac","ogg","aac","m4a","mkv","mov","avi","webm"]);

function addDragDrop(node) {
    node.onDragOver = function(e) {
        if (e.dataTransfer?.types?.includes("Files")) {
            e.preventDefault();
            return true;
        }
    };

    node.onDrop = async function(e) {
        const files = e.dataTransfer?.files;
        if (!files?.length) return;
        const file = files[0];
        const ext = file.name.split(".").pop().toLowerCase();
        if (!AUDIO_EXTS.has(ext)) return;
        e.preventDefault();

        const pathW = node.widgets?.find(w => w.name === "media_path");
        if (!pathW) return;

        const orig = pathW.value;
        pathW.value = "Uploading…";
        node.setDirtyCanvas(true, true);

        try {
            const path = await uploadAudioFile(file);
            pathW.value = path;
            // probe duration and update timeline
            const tw = node.widgets?.find(w => w.name === "__sv_timeline");
            if (tw) {
                const dur = await probeFileDuration(path);
                if (dur > 0) tw._probedDuration = dur;
            }
        } catch (err) {
            pathW.value = orig;
            console.error("[SupaVoice] upload failed:", err);
        }
        node.setDirtyCanvas(true, true);
    };
}

// ── Timeline widget ───────────────────────────────────────────────────────────

const TH       = 62;   // total widget height px
const BAR_Y    = 18;   // bar top offset from widget y
const BAR_H    = 26;   // bar height
const MARGIN   = 14;   // left/right margin before handle zone
const HDL_W    = 9;    // handle width
const SNAP_PX  = 14;   // click snap radius for handles

function makeTimelineWidget(node, cfg) {
    const widget = {
        name:    "__sv_timeline",
        type:    "__sv_timeline",
        y:       0,
        options: { serialize: false },

        _probedDuration: 0,  // set after file probe
        _dragging:       null,
        _lastY:          0,

        // ── helpers ─────────────────────────────────────────────────────────

        _w(node) {
            return {
                startW: node.widgets?.find(w => w.name === cfg.start)  ?? null,
                endW:   cfg.end      ? node.widgets?.find(w => w.name === cfg.end)      ?? null : null,
                durW:   cfg.duration ? node.widgets?.find(w => w.name === cfg.duration) ?? null : null,
            };
        },

        _range(node) {
            const { startW, endW, durW } = this._w(node);
            const start = startW?.value ?? 0;
            let end;
            if (endW && endW.value > 0) {
                end = endW.value;
            } else {
                end = start + (durW?.value ?? 5);
            }
            // total: probed, or end * 1.3 + 10 as dynamic fallback
            const total = this._probedDuration > 0
                ? Math.max(this._probedDuration, end + 0.5)
                : Math.max(end * 1.3 + 10, 30);
            return { start, end, total };
        },

        _barX(node) {
            return MARGIN + HDL_W;
        },

        _barW(node) {
            return node.size[0] - 2 * (MARGIN + HDL_W);
        },

        // ── LiteGraph interface ──────────────────────────────────────────────

        computeSize(width) {
            return [width, TH];
        },

        draw(ctx, node, widgetWidth, y, _H) {
            this._lastY = y;
            const { start, end, total } = this._range(node);
            const barX = this._barX(node);
            const barW = this._barW(node);
            const barY = y + BAR_Y;

            // Track background
            ctx.fillStyle = "#1a1a1a";
            ctx.beginPath();
            ctx.roundRect(barX, barY, barW, BAR_H, 4);
            ctx.fill();

            // Selected region
            const sx = barX + (start / total) * barW;
            const ex = barX + (end   / total) * barW;
            const selW = Math.max(0, ex - sx);
            if (selW > 0) {
                ctx.fillStyle = "#1a4f7a";
                ctx.beginPath();
                ctx.roundRect(sx, barY, selW, BAR_H, 2);
                ctx.fill();
            }

            // Border
            ctx.strokeStyle = "#404040";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.roundRect(barX, barY, barW, BAR_H, 4);
            ctx.stroke();

            // Tick marks (rough guide every ~10%)
            ctx.strokeStyle = "#2a2a2a";
            ctx.lineWidth = 1;
            for (let i = 1; i < 10; i++) {
                const tx = barX + (i / 10) * barW;
                ctx.beginPath();
                ctx.moveTo(tx, barY + 2);
                ctx.lineTo(tx, barY + BAR_H - 2);
                ctx.stroke();
            }

            // Draw a handle
            const drawHandle = (hx, label, color) => {
                ctx.fillStyle = color;
                ctx.beginPath();
                ctx.roundRect(hx - HDL_W / 2, barY - 5, HDL_W, BAR_H + 10, 3);
                ctx.fill();

                ctx.fillStyle = "#e0e0e0";
                ctx.font = "bold 9px monospace";
                ctx.textAlign = "center";
                ctx.fillText(label, hx, barY - 7);
            };

            const exClamped = Math.max(sx + HDL_W + 1, ex);
            drawHandle(sx,        fmt(start), "#4a9edd");
            drawHandle(exClamped, fmt(end),   "#dd884a");

            // Duration label at bottom
            const dur = Math.max(0, end - start);
            ctx.fillStyle = "#707070";
            ctx.font = "10px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("dur: " + fmt(dur) + " / total: " + fmt(total), barX + barW / 2, y + TH - 4);
        },

        mouse(event, pos, node) {
            const type = event.type;
            const x    = pos[0];
            const { start, end, total } = this._range(node);
            const { startW, endW, durW } = this._w(node);
            const barX = this._barX(node);
            const barW = this._barW(node);

            const sx        = barX + (start / total) * barW;
            const exClamped = Math.max(sx + HDL_W + 1, barX + (end / total) * barW);

            if (type === "mousedown" || type === "pointerdown") {
                if (Math.abs(x - sx)        <= SNAP_PX) { this._dragging = "start"; return true; }
                if (Math.abs(x - exClamped) <= SNAP_PX) { this._dragging = "end";   return true; }
                return false;
            }

            if ((type === "mousemove" || type === "pointermove") && this._dragging) {
                const frac = clamp((x - barX) / barW, 0, 1);
                const t    = frac * total;

                if (this._dragging === "start") {
                    const newStart = clamp(t, 0, end - 0.05);
                    if (startW) startW.value = Math.round(newStart * 100) / 100;
                } else {
                    const newEnd = clamp(t, start + 0.05, total);
                    if (endW && cfg.end) {
                        endW.value = Math.round(newEnd * 100) / 100;
                    } else if (durW) {
                        durW.value = Math.round(Math.max(0.05, newEnd - start) * 100) / 100;
                    }
                }
                node.setDirtyCanvas(true, true);
                return true;
            }

            if (type === "mouseup" || type === "pointerup") {
                this._dragging = null;
                return false;
            }

            return false;
        },
    };

    // Insert timeline right after the start_seconds widget
    const idx = node.widgets?.findIndex(w => w.name === cfg.start) ?? -1;
    node.widgets.splice(idx >= 0 ? idx + 1 : node.widgets.length, 0, widget);

    // When the user types a new path, probe duration automatically
    const pathW = node.widgets?.find(w => w.name === "media_path");
    if (pathW) {
        const origCb = pathW.callback?.bind(pathW);
        pathW.callback = async function(v) {
            origCb?.(v);
            if (v && v !== "Uploading…") {
                const dur = await probeFileDuration(v);
                if (dur > 0) {
                    widget._probedDuration = dur;
                    node.setDirtyCanvas(true, true);
                }
            }
        };
    }

    return widget;
}

// ── Extension registration ────────────────────────────────────────────────────

app.registerExtension({
    name: "SupaVoice.AudioNodes",

    nodeCreated(node) {
        const cls = node.comfyClass;
        if (!MEDIA_NODES.includes(cls)) return;

        addDragDrop(node);

        const cfg = TIMELINE_CFG[cls];
        if (cfg) makeTimelineWidget(node, cfg);
    },
});
