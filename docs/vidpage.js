/* Video player used by multihead.html and world3d.html. No libraries.
   VidPage(root, items): items = [{ id, title, sub, file, caption }] (caption is HTML shown under the video).
   Controls: play / pause, restart, speed 0.25x / 0.5x / 1x, a timeline you can click or drag (the video is asked for one
   frame at a time, always the latest position, so it never falls behind a fast drag). Space plays and pauses.
   Each file is read whole into memory first (as on the comparison page) so seeking works on simple web servers
   that do not answer range requests; if that fails the file is streamed directly. */
(function () {
  "use strict";
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  var PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13a.6.6 0 0 0 .9.5l10.4-6.5a.6.6 0 0 0 0-1L8.9 5a.6.6 0 0 0-.9.5z" fill="currentColor"/></svg>';
  var PAUSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor"/><rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor"/></svg>';
  var RESTART = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5v14M19 6.2v11.6a.6.6 0 0 1-.9.5L9 12.5a.6.6 0 0 1 0-1l9.1-5.8a.6.6 0 0 1 .9.5z" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  function fmt(t) { t = Math.max(0, t || 0); var m = Math.floor(t / 60), s = t - m * 60; return m + ":" + (s < 10 ? "0" : "") + s.toFixed(1); }

  window.VidPage = function (root, items) {
    var cur = null, blobs = {}, rate = 1, scrub = null, pending = null, dragging = false, token = 0;
    root.classList.add("vp");
    root.innerHTML =
      '<div class="vp-picks" role="group" aria-label="Videos"></div>' +
      '<div class="vp-stage"><video muted playsinline preload="auto"></video><div class="vp-load" hidden>Loading the video...</div></div>' +
      '<div class="vp-ctl">' +
      '<button class="vp-btn vp-play" type="button" aria-label="Play"></button>' +
      '<button class="vp-btn vp-restart" type="button" aria-label="Restart" title="Restart">' + RESTART + '</button>' +
      '<span class="vp-speed" role="group" aria-label="Speed"></span>' +
      '<span class="vp-time">0:00.0 / 0:00.0</span>' +
      '<div class="vp-bar" tabindex="0" role="slider" aria-label="Position in the video" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="vp-fill"></div><div class="vp-thumb"></div></div>' +
      '</div><div class="cap"></div>';
    var $ = function (s) { return root.querySelector(s); };
    var video = $("video"), stage = $(".vp-stage"), bar = $(".vp-bar"), fill = $(".vp-fill"), thumb = $(".vp-thumb"), playBtn = $(".vp-play"), loading = $(".vp-load");

    var picks = $(".vp-picks");
    if (items.length < 2) picks.hidden = true;
    picks.innerHTML = items.map(function (it) { return '<button class="vp-pick" type="button" data-id="' + esc(it.id) + '" aria-pressed="false">' + esc(it.title) + (it.sub ? "<small>" + esc(it.sub) + "</small>" : "") + "</button>"; }).join("");
    Array.prototype.forEach.call(picks.querySelectorAll(".vp-pick"), function (b) {
      b.addEventListener("click", function () { select(items.filter(function (i) { return i.id === b.dataset.id; })[0]); });
    });
    var sp = $(".vp-speed");
    [0.25, 0.5, 1].forEach(function (r) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = r + "x"; b.setAttribute("aria-pressed", r === 1 ? "true" : "false");
      b.addEventListener("click", function () { rate = r; video.playbackRate = r; Array.prototype.forEach.call(sp.children, function (c) { c.setAttribute("aria-pressed", c === b ? "true" : "false"); }); });
      sp.appendChild(b);
    });

    function dur() { return video.duration && isFinite(video.duration) ? video.duration : 0; }
    function now() { return scrub != null ? scrub : (video.currentTime || 0); }
    function paint() {
      var d = dur(), t = now(), f = d ? Math.min(1, t / d) : 0;
      fill.style.width = (f * 100) + "%"; thumb.style.left = (f * 100) + "%";
      $(".vp-time").textContent = fmt(t) + " / " + fmt(d);
      bar.setAttribute("aria-valuenow", Math.round(f * 100));
      playBtn.innerHTML = video.paused || video.ended ? PLAY : PAUSE;
      playBtn.setAttribute("aria-label", video.paused || video.ended ? "Play" : "Pause");
    }
    function loop() { paint(); requestAnimationFrame(loop); }
    requestAnimationFrame(loop);

    function seek(t) {
      var d = dur(); if (!d) return;
      t = Math.max(0, Math.min(d - 0.04, t)); scrub = t;
      if (video.seeking) pending = t; else video.currentTime = t;
    }
    video.addEventListener("seeked", function () {
      if (pending != null) { var p = pending; pending = null; video.currentTime = p; }
      else if (!dragging) scrub = null;
    });
    function toggle() { if (video.paused || video.ended) { if (video.ended) video.currentTime = 0; video.play().catch(function () {}); } else video.pause(); }
    playBtn.addEventListener("click", toggle);
    $(".vp-restart").addEventListener("click", function () { scrub = null; pending = null; video.currentTime = 0; video.play().catch(function () {}); });
    video.addEventListener("click", toggle);
    function at(e) { var r = bar.getBoundingClientRect(); return (Math.max(0, Math.min(1, (e.clientX - r.left) / r.width))) * dur(); }
    bar.addEventListener("pointerdown", function (e) { dragging = true; bar.setPointerCapture(e.pointerId); seek(at(e)); e.preventDefault(); });
    bar.addEventListener("pointermove", function (e) { if (dragging) seek(at(e)); });
    function up() { dragging = false; if (!video.seeking && pending == null) scrub = null; }
    bar.addEventListener("pointerup", up); bar.addEventListener("pointercancel", up);
    bar.addEventListener("keydown", function (e) {
      if (e.key === "ArrowLeft") { seek(now() - 1); e.preventDefault(); } else if (e.key === "ArrowRight") { seek(now() + 1); e.preventDefault(); }
      else if (e.key === " ") { toggle(); e.preventDefault(); }
    });
    root.addEventListener("keydown", function (e) { if (e.key === " " && e.target === root) { toggle(); e.preventDefault(); } });
    root.tabIndex = -1;

    function size(it) {
      // The stage takes the video's own shape once it is known; before that a 16:9 box.
      stage.style.aspectRatio = it.w && it.h ? it.w + " / " + it.h : "16 / 9";
    }
    function select(it) {
      if (!it) return;
      var my = ++token; cur = it; scrub = null; pending = null;
      video.pause(); size(it);
      Array.prototype.forEach.call(picks.querySelectorAll(".vp-pick"), function (b) { b.setAttribute("aria-pressed", b.dataset.id === it.id ? "true" : "false"); });
      $(".cap").innerHTML = it.caption || "";
      var set = function (src) {
        if (my !== token) return;
        video.src = src; video.playbackRate = rate; video.load(); loading.hidden = true;
      };
      if (blobs[it.id]) return set(blobs[it.id]);
      loading.hidden = false;
      fetch(it.file).then(function (r) { if (!r.ok) throw 0; return r.blob(); }).then(function (b) {
        blobs[it.id] = URL.createObjectURL(b); set(blobs[it.id]);
      }).catch(function () { set(it.file); });
    }
    video.addEventListener("loadedmetadata", function () {
      if (cur && !cur.w) { stage.style.aspectRatio = video.videoWidth + " / " + video.videoHeight; }
      stage.style.maxWidth = video.videoHeight > video.videoWidth ? "min(100%, calc(70vh * " + (video.videoWidth / video.videoHeight).toFixed(3) + "))" : "100%";
    });
    select(items[0]);
    return { select: select, video: video };
  };
})();
