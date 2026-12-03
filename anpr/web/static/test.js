/* Test image result: polls the job until the recognizer answers, then draws boxes and the verdict. */
(function () {
  "use strict";
  var C = window.ANPR_TEST, $ = function (id) { return document.getElementById(id); };
  var NS = "http://www.w3.org/2000/svg";
  function fmt(s, kw) { return s.replace(/\{(\w+)\}/g, function (_, k) { return kw[k]; }); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

  function drawBoxes(res) {
    var svg = $("boxes"); if (!svg) return;
    svg.setAttribute("viewBox", "0 0 " + res.width + " " + res.height);
    svg.innerHTML = "";
    res.reads.forEach(function (r, i) {
      if (!r.box) return;
      var b = r.box;
      ["halo", i === res.best ? "box best" : "box"].forEach(function (cls) {  /* dark halo under a bright line */
        var rect = document.createElementNS(NS, "rect");
        rect.setAttribute("x", b[0]); rect.setAttribute("y", b[1]);
        rect.setAttribute("width", b[2] - b[0]); rect.setAttribute("height", b[3] - b[1]);
        rect.setAttribute("class", cls);
        rect.setAttribute("vector-effect", "non-scaling-stroke");
        svg.appendChild(rect);
      });
    });
  }

  function show(job) {
    $("pending").hidden = job.status === "done" || job.status === "error";
    $("stale").hidden = !job.stale;
    if (job.status === "error") {
      var e = $("error"); e.hidden = false; e.textContent = fmt(C.t.error, { error: (job.result || {}).error || "?" });
      return true;
    }
    if (job.status !== "done") return false;
    var res = job.result;
    drawBoxes(res);
    $("result").hidden = false;
    var box = $("verdict"), digit = $("v-digit");
    if (res.decision === 1) { box.className = "verdict go"; digit.textContent = "1"; $("v-word").textContent = C.t.open; }
    else if (res.decision === 0) { box.className = "verdict stop"; digit.textContent = "0"; $("v-word").textContent = C.t.refuse; }
    else { box.className = "verdict idle"; digit.textContent = "–"; $("v-word").textContent = C.t.none; }
    var best = res.best != null ? res.reads[res.best] : null;
    $("v-sub").textContent = (best ? best.text + " – " : "") + (job.reason_text || "");
    if (best && res.decision === 0 && res.reason === "unknown") {
      var a = el("a", "small-link", C.t.add);
      a.href = C.newPlate + "?plate=" + encodeURIComponent(best.text) + "&country=" + encodeURIComponent(best.country || "");
      $("v-sub").appendChild(document.createTextNode(" ")); $("v-sub").appendChild(a);
    }
    var tb = $("reads"); tb.innerHTML = "";
    res.reads.forEach(function (r, i) {
      var tr = el("tr", i === res.best ? "used" : "");
      tr.appendChild(el("td", "mono-plate", r.text));
      tr.appendChild(el("td", "", r.country ? r.country + " " + Math.round(r.country_prob * 100) + "%" : "–"));
      tr.appendChild(el("td", "num", Math.round(r.conf * 100) + "%"));
      tr.appendChild(el("td", "num", Math.round(r.det_score * 100) + "%"));
      tr.appendChild(el("td", "", r.text_ok ? C.t.yes : C.t.no));
      tb.appendChild(tr);
    });
    $("reads-table").hidden = !res.reads.length;
    var note = (res.best != null && res.reads.length > 1 ? C.t.used + " " : "") + fmt(C.t.one, { k: res.votes_k });
    if (res.timings && res.timings.total_ms != null) note += " " + fmt(C.t.time, { ms: Math.round(res.timings.total_ms) });
    if (res.event_id) note += " " + fmt(C.t.event, { id: res.event_id });
    $("note").textContent = note;
    return true;
  }

  function poll() {
    var x = new XMLHttpRequest();
    x.open("GET", C.api, true);
    x.onload = function () {
      if (x.status === 401) { location.reload(); return; }
      if (x.status !== 200) { setTimeout(poll, 2000); return; }
      if (!show(JSON.parse(x.responseText))) setTimeout(poll, 500);
    };
    x.onerror = function () { setTimeout(poll, 2000); };
    x.send();
  }
  poll();
})();
