const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileListEl = document.getElementById("fileList");
const processBtn = document.getElementById("processBtn");
const statusLine = document.getElementById("statusLine");
const keyWarning = document.getElementById("keyWarning");
const log = document.getElementById("log");
const askForm = document.getElementById("askForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

let selectedFiles = [];

// --- file selection -------------------------------------------------
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  addFiles(e.dataTransfer.files);
});
fileInput.addEventListener("change", () => addFiles(fileInput.files));

function addFiles(fileListArg) {
  for (const f of fileListArg) {
    if (f.type === "application/pdf" && !selectedFiles.some((sf) => sf.name === f.name)) {
      selectedFiles.push(f);
    }
  }
  renderFileList();
}

function renderFileList() {
  fileListEl.innerHTML = "";
  selectedFiles.forEach((f, i) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = f.name;
    const remove = document.createElement("button");
    remove.className = "remove";
    remove.setAttribute("aria-label", `Remove ${f.name}`);
    remove.textContent = "✕";
    remove.onclick = () => {
      selectedFiles.splice(i, 1);
      renderFileList();
    };
    li.appendChild(name);
    li.appendChild(remove);
    fileListEl.appendChild(li);
  });
  processBtn.disabled = selectedFiles.length === 0;
}

// --- processing -------------------------------------------------------
processBtn.addEventListener("click", async () => {
  if (selectedFiles.length === 0) return;

  processBtn.disabled = true;
  setStatus(`Indexing ${selectedFiles.length} file(s) — this can take a minute…`, "");

  const formData = new FormData();
  selectedFiles.forEach((f) => formData.append("files", f));

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      setStatus(data.detail || "Something went wrong while processing.", "error");
      processBtn.disabled = false;
      return;
    }

    setStatus(`Ready — indexed ${data.files.length} file(s).`, "ready");
    questionInput.disabled = false;
    askBtn.disabled = false;
    processBtn.disabled = false;
    questionInput.focus();
    clearEmptyState();
  } catch (err) {
    setStatus("Couldn't reach the server. Check your connection and try again.", "error");
    processBtn.disabled = false;
  }
});

function setStatus(text, kind) {
  statusLine.textContent = text;
  statusLine.className = "status-line" + (kind ? " " + kind : "");
}

function clearEmptyState() {
  const empty = log.querySelector(".empty-state");
  if (empty) empty.remove();
}

// --- asking questions ---------------------------------------------------
askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  clearEmptyState();
  questionInput.value = "";
  questionInput.disabled = true;
  askBtn.disabled = true;

  const entry = document.createElement("div");
  entry.className = "entry";
  entry.innerHTML = `<p class="q">${escapeHtml(question)}</p><div class="a loading">Searching + reranking…</div>`;
  log.appendChild(entry);
  entry.scrollIntoView({ behavior: "smooth", block: "end" });

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    const answerEl = entry.querySelector(".a");

    if (!res.ok) {
      answerEl.className = "a error";
      answerEl.textContent = data.detail || "Couldn't get an answer for that.";
    } else {
      answerEl.className = "a";
      answerEl.textContent = data.answer;

      if (data.sources && data.sources.length) {
        const strip = document.createElement("div");
        strip.className = "citations";
        data.sources.forEach((s) => {
          const tab = document.createElement("span");
          tab.className = "tab";
          tab.textContent = s;
          strip.appendChild(tab);
        });
        entry.appendChild(strip);
      }
    }
  } catch (err) {
    entry.querySelector(".a").className = "a error";
    entry.querySelector(".a").textContent = "Couldn't reach the server. Try again.";
  }

  questionInput.disabled = false;
  askBtn.disabled = false;
  questionInput.focus();
  entry.scrollIntoView({ behavior: "smooth", block: "end" });
});

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// --- restore state on page load (e.g. after refresh) ---------------------
(async function init() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    if (!data.groq_key_set) keyWarning.hidden = false;

    if (data.ready) {
      setStatus(`Ready — indexed ${data.files.length} file(s).`, "ready");
      questionInput.disabled = false;
      askBtn.disabled = false;
      clearEmptyState();
    }
  } catch (err) {
    // Backend not reachable yet — leave default state.
  }
})();
