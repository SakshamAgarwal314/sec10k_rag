const state = {
  filings: [],
  busy: false,
};

const elements = {
  form: document.querySelector("#researchForm"),
  question: document.querySelector("#question"),
  item: document.querySelector("#itemFilter"),
  topK: document.querySelector("#topK"),
  tickerOptions: document.querySelector("#tickerOptions"),
  askButton: document.querySelector("#askButton"),
  localStatus: document.querySelector("#localStatus"),
  filingList: document.querySelector("#filingList"),
  coverageMetrics: document.querySelector("#coverageMetrics"),
  emptyState: document.querySelector("#emptyState"),
  loadingState: document.querySelector("#loadingState"),
  loadingTitle: document.querySelector("#loadingTitle"),
  loadingMessage: document.querySelector("#loadingMessage"),
  errorState: document.querySelector("#errorState"),
  errorMessage: document.querySelector("#errorMessage"),
  answerView: document.querySelector("#answerView"),
  answerHeading: document.querySelector("#answerHeading"),
  answerMode: document.querySelector("#answerMode"),
  answerText: document.querySelector("#answerText"),
  sourceCount: document.querySelector("#sourceCount"),
  sourceList: document.querySelector("#sourceList"),
};

function setVisible(active) {
  ["emptyState", "loadingState", "errorState", "answerView"].forEach((key) => {
    elements[key].hidden = key !== active;
  });
}

function setBusy(busy) {
  state.busy = busy;
  elements.askButton.disabled = busy;
  if (!busy) return;
  setVisible("loadingState");
  elements.loadingTitle.textContent = "Building a grounded response";
  elements.loadingMessage.textContent =
    "Retrieving evidence, checking support, and running the answer model…";
}

function selectedTickers() {
  return [...document.querySelectorAll('input[name="ticker"]:checked')].map(
    (input) => input.value,
  );
}

function requestPayload() {
  const tickers = selectedTickers();
  return {
    question: elements.question.value.trim(),
    tickers: tickers.length ? tickers : null,
    item: elements.item.value || null,
    top_k: Number(elements.topK.value),
  };
}

function sourceCard(source, displayRank) {
  const details = document.createElement("details");
  details.className = "source-card";

  const summary = document.createElement("summary");
  const rank = document.createElement("span");
  rank.className = "source-rank";
  rank.textContent = String(displayRank);

  const title = document.createElement("span");
  title.className = "source-title";
  const titleStrong = document.createElement("strong");
  titleStrong.textContent = `${source.ticker} ${source.report_year} · Item ${source.item}`;
  const titleMeta = document.createElement("span");
  titleMeta.textContent = `${source.section_title} · ${source.chunk_id}`;
  title.append(titleStrong, titleMeta);

  const score = document.createElement("span");
  score.className = "score";
  score.textContent = Number.isFinite(source.score)
    ? `${source.score.toFixed(3)} similarity`
    : "Source passage";
  summary.append(rank, title, score);

  const body = document.createElement("div");
  body.className = "source-body";
  const passage = document.createElement("p");
  passage.textContent = source.text;
  const link = document.createElement("a");
  link.className = "source-link";
  link.href = source.filing_url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = "Open original SEC filing";
  body.append(passage, link);

  details.append(summary, body);
  return details;
}

function renderSources(sources) {
  elements.sourceList.replaceChildren();
  elements.sourceCount.textContent = sources.length
    ? `${sources.length} passage${sources.length === 1 ? "" : "s"}`
    : "No supporting evidence";
  sources.forEach((source, index) => {
    elements.sourceList.append(sourceCard(source, source.rank || index + 1));
  });
}

function renderAnswer(data) {
  elements.answerHeading.textContent = "Grounded answer";
  const modeLabels = {
    generated: "Generated synthesis",
    extractive: "Exact filing evidence",
    insufficient: "More data needed",
  };
  const modeLabel = modeLabels[data.mode] || "Grounded response";
  elements.answerMode.textContent =
    data.mode === "generated" && data.model
      ? `${modeLabel} · ${data.model.split("/").pop()}${data.verified ? " · double-checked" : ""}`
      : modeLabel;
  elements.answerText.textContent = data.answer;
  renderSources(data.sources);
  setVisible("answerView");
}

function renderError(message) {
  elements.errorMessage.textContent = message;
  setVisible("errorState");
}

async function submitResearch() {
  if (state.busy) return;
  const payload = requestPayload();
  if (!payload.question) {
    elements.question.focus();
    renderError("Enter a research question before submitting.");
    return;
  }

  setBusy(true);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "The local service returned an error.");
    }
    renderAnswer(data);
  } catch (error) {
    renderError(error.message || "Could not reach the local research service.");
  } finally {
    setBusy(false);
  }
}

function renderTickerOptions(filings) {
  elements.tickerOptions.replaceChildren();
  filings.forEach((filing) => {
    const label = document.createElement("label");
    label.className = "ticker-option";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.name = "ticker";
    input.value = filing.ticker;
    input.checked = true;
    const text = document.createElement("span");
    text.textContent = filing.ticker;
    label.append(input, text);
    elements.tickerOptions.append(label);
  });
}

function renderCoverage(data) {
  elements.filingList.replaceChildren();
  data.filings.forEach((filing) => {
    const row = document.createElement("div");
    row.className = "filing-chip";
    const name = document.createElement("strong");
    name.textContent = `${filing.ticker} ${filing.report_year}`;
    const count = document.createElement("span");
    count.textContent = `${filing.chunk_count} chunks`;
    row.append(name, count);
    elements.filingList.append(row);
  });
  if (!data.filings.length) {
    elements.filingList.textContent = "No local indexes found.";
  }

  const baseline = data.baseline;
  if (baseline?.hit_at_5 !== undefined) {
    elements.coverageMetrics.textContent =
      `Current internal baseline: ${(baseline.hit_at_5 * 100).toFixed(1)}% Hit@5 · provisional`;
  } else {
    elements.coverageMetrics.textContent = "Local search indexes";
  }
}

async function initialize() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok) throw new Error("Health check failed");
    state.filings = data.filings || [];
    renderTickerOptions(state.filings);
    renderCoverage(data);
    document.querySelector("#privacyNote").textContent = data.local_only
      ? "No document text leaves this machine."
      : "Search runs locally; questions and matching passages go to Groq.";
    document.querySelector("#modelNote").textContent =
      `BGE retrieval + ${data.generation_model.split("/").pop()} answers`;
    elements.localStatus.classList.toggle("ready", data.status === "ready");
    elements.localStatus.querySelector("span:last-child").textContent =
      data.status === "ready" ? "Local index ready" : "Index setup required";
  } catch {
    elements.localStatus.querySelector("span:last-child").textContent =
      "Local service unavailable";
    elements.filingList.textContent = "Could not load local index status.";
  }
}

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitResearch();
});

elements.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});

document.querySelectorAll(".example-question").forEach((button) => {
  button.addEventListener("click", () => {
    elements.question.value = button.dataset.question;
    elements.item.value = button.dataset.item || "";
    const target = button.dataset.ticker;
    document.querySelectorAll('input[name="ticker"]').forEach((input) => {
      input.checked = target === "ALL" || input.value === target;
    });
    elements.question.focus();
  });
});

initialize();
