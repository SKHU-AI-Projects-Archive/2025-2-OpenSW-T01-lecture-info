const chatView = document.querySelector("#chat-view");
const libraryView = document.querySelector("#library-view");
const welcome = document.querySelector("#welcome");
const chatThread = document.querySelector("#chat-thread");
const questionForm = document.querySelector("#question-form");
const questionInput = document.querySelector("#question-input");
const sendButton = document.querySelector("#send-button");
const historyList = document.querySelector("#history-list");
const savedCount = document.querySelector("#saved-count");
const courseFilters = document.querySelector("#course-filters");
const courseSearch = document.querySelector("#course-search");
const courseCategory = document.querySelector("#course-category");
const courseGrid = document.querySelector("#course-grid");
const resultCount = document.querySelector("#result-count");
const libraryStatus = document.querySelector("#library-status");
const libraryStatusText = document.querySelector("#library-status-text");
const libraryStatusAction = document.querySelector("#library-status-action");
const menuToggle = document.querySelector("#menu-toggle");
const sidebar = document.querySelector("#sidebar");
const sidebarCover = document.querySelector("#sidebar-cover");
const workspace = document.querySelector(".workspace");
const mobile = matchMedia("(max-width: 760px)");
const aboutDialog = document.querySelector("#about-dialog");
const answerStatus = document.querySelector("#answer-status");
const toast = document.querySelector("#toast");

const historyKey = "lecture-info:history";
const savedKey = "lecture-info:saved-courses";
const viewTitles = { chat: "강의 도우미", catalog: "강의 찾기", saved: "저장한 강의" };
let threads = readList(historyKey);
const savedCourses = new Set(readList(savedKey));
let view = "chat";
let activeThread = null;
let pendingTurn = null;
let courses = null;
let loadingCourses = false;
let courseLoadError = false;
let toastTimeout;

function readList(key) {
  try {
    const value = JSON.parse(localStorage.getItem(key));
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function storeList(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    showToast("브라우저 저장 공간을 사용할 수 없어 이번 방문에만 유지됩니다.");
  }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const glyph = element("span", "icon icon-" + name);
  glyph.setAttribute("aria-hidden", "true");
  return glyph;
}

function button(className, label, action) {
  const control = element("button", className, label);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

function showToast(message) {
  clearTimeout(toastTimeout);
  toast.textContent = message;
  toast.hidden = false;
  toastTimeout = setTimeout(() => { toast.hidden = true; }, 2800);
}

function setSidebar(open, restoreFocus = false) {
  const expanded = open && mobile.matches;
  sidebar.classList.toggle("is-open", expanded);
  sidebar.inert = mobile.matches && !expanded;
  workspace.inert = expanded;
  sidebarCover.hidden = !expanded;
  menuToggle.setAttribute("aria-expanded", String(expanded));
  if (expanded) sidebar.querySelector(".brand").focus();
  if (restoreFocus) menuToggle.focus();
}

function showView(nextView) {
  view = nextView;
  setSidebar(false);
  document.querySelector("#view-title").textContent = viewTitles[view];
  for (const control of sidebar.querySelectorAll(".navigation [data-view]")) {
    if (control.dataset.view === view) {
      control.setAttribute("aria-current", "page");
    } else {
      control.removeAttribute("aria-current");
    }
  }
  chatView.hidden = view !== "chat";
  libraryView.hidden = view === "chat";
  document.querySelector(".top-search").hidden = view === "catalog";
  window.scrollTo(0, 0);

  if (view === "chat") {
    renderChat();
    updateComposer();
  } else {
    renderLibrary();
    if (view === "catalog" || savedCourses.size) loadCourses();
  }

  renderHistory();
  document.querySelector("#main-content").focus({ preventScroll: true });
}

function renderHistory() {
  document.querySelector("#history-empty").hidden = threads.length > 0;
  historyList.replaceChildren(...threads.map((thread) => {
    const firstQuestion = thread.turns[0].question;
    const item = element("li", "history-item");
    const control = button("history-button", "", () => {
      activeThread = thread;
      questionInput.value = "";
      showView("chat");
      scrollToLatestTurn();
    });
    control.title = firstQuestion;
    if (view === "chat" && thread === activeThread) {
      control.setAttribute("aria-current", "true");
    }
    control.append(icon("clock"), element("span", "history-button-text", firstQuestion));
    item.append(control);
    return item;
  }));
}

function renderChat() {
  const turns = activeThread?.turns ?? [];
  welcome.hidden = turns.length > 0;
  chatThread.hidden = turns.length === 0;
  chatThread.replaceChildren(...turns.map((turn) => {
    const row = element("article", "chat-turn");
    const answerRow = element("div", "answer-row");
    const mark = element("span", "brand-mark answer-mark");
    mark.append(icon("book"));
    const card = element("div", "answer-card");
    card.append(element("span", "answer-label", "Lecture Info"));

    if (turn.answer) {
      const answerText = element("p", "answer-text");
      for (const part of turn.answer.split(/(\*\*[^*\n]+\*\*)/g)) {
        if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
          answerText.append(element("strong", "", part.slice(2, -2)));
        } else {
          answerText.append(part);
        }
      }
      card.append(answerText);
    } else if (turn === pendingTurn) {
      const loading = element("p", "answer-text answer-loading", "강의 자료를 찾아 답변을 작성하고 있어요.");
      loading.prepend(element("span", "loading-dot"));
      card.append(loading);
    } else {
      card.append(element("p", "answer-text", "답변을 불러오지 못했어요. 다시 시도해 주세요."));
      const tools = element("div", "answer-tools");
      const retry = button("secondary-button", "다시 시도", () => requestAnswer(activeThread, turn));
      retry.disabled = Boolean(pendingTurn);
      tools.append(retry);
      card.append(tools);
    }

    answerRow.append(mark, card);
    row.append(element("p", "question-bubble", turn.question), answerRow);
    return row;
  }));
}

function scrollToLatestTurn() {
  if (chatThread.lastElementChild) window.scrollTo(0, document.documentElement.scrollHeight);
}

function updateComposer() {
  questionInput.style.height = "auto";
  questionInput.style.height = questionInput.scrollHeight + "px";
  questionInput.style.overflowY = questionInput.scrollHeight > questionInput.clientHeight ? "auto" : "hidden";
  sendButton.disabled = !questionInput.value.trim() || Boolean(pendingTurn);
}

function prepareQuestion(question) {
  if (view !== "chat") {
    activeThread = null;
    showView("chat");
  }
  questionInput.value = question;
  updateComposer();
  questionInput.focus();
}

async function requestAnswer(thread, turn) {
  if (pendingTurn) return;

  pendingTurn = turn;
  answerStatus.textContent = "답변 작성 중입니다.";
  renderChat();
  updateComposer();
  scrollToLatestTurn();

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: turn.question }),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error("Chat request failed");
    const data = await response.json();
    if (typeof data.answer !== "string" || !data.answer.trim()) throw new Error("Missing answer");
    turn.answer = data.answer.trim();
    answerStatus.textContent = "답변이 도착했습니다.";
  } catch {
    answerStatus.textContent = "답변을 불러오지 못했습니다.";
  } finally {
    clearTimeout(timeout);
    pendingTurn = null;
    storeList(historyKey, threads);
    if (view === "chat") {
      renderChat();
      updateComposer();
      if (activeThread === thread) scrollToLatestTurn();
    }
  }
}

function sendQuestion(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || pendingTurn) return;

  if (!activeThread) activeThread = { turns: [] };
  const turn = { question, answer: null };
  activeThread.turns.push(turn);
  threads = [activeThread, ...threads.filter((thread) => thread !== activeThread)].slice(0, 15);
  storeList(historyKey, threads);
  renderHistory();
  questionInput.value = "";
  questionInput.focus({ preventScroll: true });
  requestAnswer(activeThread, turn);
}

async function loadCourses() {
  if (courses || loadingCourses) return;

  loadingCourses = true;
  courseLoadError = false;
  renderLibrary();
  try {
    const response = await fetch("/api/courses");
    if (!response.ok) throw new Error("Course request failed");
    courses = await response.json();
    const categories = new Set(courses.map((course) => course.category).filter(Boolean));
    courseCategory.append(...[...categories].sort().map((category) => new Option(category)));
  } catch {
    courseLoadError = true;
    courses = null;
  } finally {
    loadingCourses = false;
    if (view !== "chat") renderLibrary();
  }
}

function updateSavedCount() {
  savedCount.textContent = savedCourses.size;
  savedCount.hidden = savedCourses.size === 0;
}

function syncSaveButton(control, course) {
  const saved = savedCourses.has(course.id);
  const label = course.name + (saved ? " 저장 취소" : " 저장");
  control.setAttribute("aria-pressed", String(saved));
  control.setAttribute("aria-label", label);
  control.title = label;
}

function toggleSaved(control, course) {
  const wasSaved = savedCourses.delete(course.id);
  if (!wasSaved) savedCourses.add(course.id);
  storeList(savedKey, [...savedCourses]);
  updateSavedCount();

  showToast(wasSaved ? "저장한 강의에서 제거했습니다." : "강의를 저장했습니다.");
  if (view === "saved") {
    renderLibrary();
    (courseGrid.querySelector(".save-course") ?? document.querySelector("#main-content")).focus();
  } else {
    syncSaveButton(control, course);
  }
}

function courseCard(course) {
  const card = element("article", "course-card");
  const header = element("div", "course-card-header");
  const bookmark = button("icon-button save-course", "", () => toggleSaved(bookmark, course));
  bookmark.append(icon("bookmark"));
  syncSaveButton(bookmark, course);
  header.append(element("span", "course-category", course.category), bookmark);

  const footer = element("div", "course-card-footer");
  if (course.rating !== null) {
    footer.append(element("span", "course-rating", "☆ " + course.rating.toFixed(1)));
  }
  footer.append(button("secondary-button", "질문하기", () => {
    prepareQuestion(course.professor + " 교수님의 " + course.name + " 강의에 대해 알려줘.");
  }));

  card.append(
    header,
    element("h2", "", course.name),
    element("p", "", [course.professor, course.department].filter(Boolean).join(" · ")),
    footer,
  );
  return card;
}

function normalizeSearch(value) {
  return value.toLocaleLowerCase("ko-KR").replace(/\s+/g, "");
}

function renderLibrary() {
  const isSavedView = view === "saved";
  document.querySelector("#library-title").textContent = viewTitles[view];
  document.querySelector("#library-description").textContent = isSavedView
    ? "관심 있는 강의를 다시 보고 바로 질문하세요."
    : "강의명이나 교수명으로 검색하고 궁금한 강의를 선택하세요.";
  courseFilters.hidden = isSavedView;
  courseGrid.replaceChildren();
  resultCount.textContent = "";
  libraryStatus.hidden = false;
  libraryStatusAction.hidden = true;

  if (isSavedView && !savedCourses.size) {
    libraryStatusText.textContent = "아직 저장한 강의가 없어요.";
    libraryStatusAction.textContent = "강의 찾기";
    libraryStatusAction.onclick = () => showView("catalog");
    libraryStatusAction.hidden = false;
    return;
  }
  if (courseLoadError) {
    libraryStatusText.textContent = "강의 목록을 불러오지 못했어요.";
    libraryStatusAction.textContent = "다시 시도";
    libraryStatusAction.onclick = loadCourses;
    libraryStatusAction.hidden = false;
    return;
  }
  if (!courses) {
    libraryStatusText.textContent = "강의 목록을 불러오는 중이에요.";
    return;
  }

  const query = normalizeSearch(courseSearch.value);
  const category = courseCategory.value;
  const results = courses.filter((course) => {
    if (isSavedView) return savedCourses.has(course.id);
    const matchesCategory = !category || category === course.category;
    const searchText = normalizeSearch([course.name, course.professor, course.department].join(" "));
    return matchesCategory && searchText.includes(query);
  });

  resultCount.textContent = "강의 " + results.length + "개";
  libraryStatus.hidden = results.length > 0;
  libraryStatusText.textContent = isSavedView ? "저장한 강의가 현재 목록에 없어요." : "검색 조건에 맞는 강의가 없어요.";
  courseGrid.append(...results.map(courseCard));
}

for (const control of document.querySelectorAll("[data-view]")) {
  control.addEventListener("click", () => showView(control.dataset.view));
}
for (const suggestion of document.querySelectorAll("[data-question]")) {
  suggestion.addEventListener("click", () => prepareQuestion(suggestion.dataset.question));
}

document.querySelector("#new-chat").addEventListener("click", () => {
  activeThread = null;
  questionInput.value = "";
  showView("chat");
  questionInput.focus();
});
questionForm.addEventListener("submit", sendQuestion);
questionInput.addEventListener("input", updateComposer);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!sendButton.disabled) questionForm.requestSubmit();
  }
});

courseSearch.addEventListener("input", renderLibrary);
courseCategory.addEventListener("change", renderLibrary);
menuToggle.addEventListener("click", () => setSidebar(true));
sidebarCover.addEventListener("click", () => setSidebar(false, true));
mobile.addEventListener("change", () => setSidebar(false));
window.addEventListener("resize", () => {
  if (view === "chat") updateComposer();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !aboutDialog.open && sidebar.classList.contains("is-open")) {
    setSidebar(false, true);
  }
});
document.querySelector("#about-button").addEventListener("click", () => aboutDialog.showModal());

setSidebar(false);
renderHistory();
updateSavedCount();
updateComposer();
