const $ = (id) => document.getElementById(id);
const RANGES = ["units_enrolled", "units_approved", "evaluations", "grade_average", "age_at_enrolment", "admission_grade"];

// Values the page doesn't ask about, set to the most common ones in the data
const FIXED = { application_order: 1, daytime: true, previous_qualification: 1, previous_qualification_grade: 133,
                units_credited: 0, units_without_evaluation: 0 };
const EVENING = new Set([8014, 9991]);

const PRESETS = {
  steady: { units_enrolled: 6, units_approved: 6, evaluations: 7, grade_average: 14, course: 9500, age_at_enrolment: 19, admission_grade: 135, application_mode: 1, scholarship: true, displaced: true },
  slipping: { units_enrolled: 6, units_approved: 3, evaluations: 8, grade_average: 11.5, course: 9254, age_at_enrolment: 19, admission_grade: 125, application_mode: 17, scholarship: false, displaced: true },
  stopped: { units_enrolled: 6, units_approved: 0, evaluations: 3, grade_average: 10, course: 9147, age_at_enrolment: 24, admission_grade: 120, application_mode: 39, scholarship: false, displaced: false },
};

for (let i = 0; i < 100; i++) $("dots").append(document.createElement("i"));

function tidy() {
  const taken = Number($("units_enrolled").value);
  $("units_approved").max = taken;               // can't pass more than were taken
  const passed = Number($("units_approved").value);
  $("grade-row").hidden = passed === 0;          // the data has no average grade when nothing was passed
  if (Number($("evaluations").value) < passed) $("evaluations").value = passed;
  RANGES.forEach((id) => { document.querySelector(`output[for=${id}]`).textContent = $(id).value; });
}

function record() {
  const r = { ...FIXED };
  RANGES.forEach((id) => { r[id] = Number($(id).value); });
  if (r.units_approved === 0) r.grade_average = 0;
  r.course = Number($("course").value);
  r.application_mode = Number($("application_mode").value);
  r.daytime = !EVENING.has(r.course);
  r.scholarship = $("scholarship").checked;
  r.displaced = $("displaced").checked;
  return r;
}

let run = 0, timer;
async function update() {
  const mine = ++run, sent = record();
  try {
    const res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(sent) });
    if (!res.ok) throw new Error(res.status);
    const d = await res.json();
    if (mine !== run) return;
    const n = Math.round(d.dropout_risk * 100);
    $("headline").textContent = `Out of 100 students with this score, expect about ${n} to drop out.`;
    [...$("dots").children].forEach((dot, i) => dot.classList.toggle("leave", i < n));
    $("flag").textContent = d.flagged
      ? `Flagged for support. The model flags anyone at ${Math.round(d.cut_off * 100)} or above.`
      : `Not flagged. The model flags anyone at ${Math.round(d.cut_off * 100)} or above.`;
    $("reasons").replaceChildren(...d.reasons.map((r) => {
      const li = document.createElement("li"), a = document.createElement("span"), b = document.createElement("span");
      a.textContent = r.factor === "Scholarship" && !sent.scholarship ? "No scholarship" : r.factor;
      const up = r.effect === "raises risk";
      b.textContent = up ? "Raises risk" : "Lowers risk";
      if (up) b.className = "up";
      li.append(a, b);
      return li;
    }));
  } catch {
    if (mine === run) $("headline").textContent = "Couldn't work out the risk. Check your connection and change a value to try again.";
  }
}

function changed() { tidy(); clearTimeout(timer); timer = setTimeout(update, 150); }

function usePreset(name) {
  const p = PRESETS[name];
  $("units_approved").max = 8;
  for (const [k, v] of Object.entries(p)) typeof v === "boolean" ? ($(k).checked = v) : ($(k).value = v);
  document.querySelectorAll(".presets button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.preset === name));
  changed();
}

document.querySelectorAll(".presets button").forEach((b) => { b.onclick = () => usePreset(b.dataset.preset); });
$("form").addEventListener("submit", (e) => e.preventDefault());
$("form").addEventListener("input", () => {
  document.querySelectorAll(".presets button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  changed();
});

fetch("/courses").then((r) => r.json()).then((courses) => {
  Object.entries(courses).sort((a, b) => a[1].localeCompare(b[1])).forEach(([code, name]) => $("course").add(new Option(name, code)));
  usePreset("slipping");
}).catch(() => { $("headline").textContent = "Couldn't load the course list. Refresh the page to try again."; });
