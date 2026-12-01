"use strict";
const $ = (id) => document.getElementById(id);
const state = {
  user: null,
  chat: null,
  busy: false,
  request: null,
  files: [],
  polling: null,
};
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
async function api(url, body) {
  const res = await fetch(
    url,
    body === undefined
      ? { credentials: "same-origin" }
      : {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await res.json();
  if (!res.ok) {
    const error = new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Проверьте поля и размер сообщения.",
    );
    error.status = res.status;
    throw error;
  }
  return data;
}
function modal(title, ...nodes) {
  $("dialog-title").textContent = title;
  $("info-content").replaceChildren(...nodes);
  if (!$("info").open) $("info").showModal();
}
$("close-info").onclick = () => $("info").close();
function options(id, rows) {
  const previous = $(id).value;
  $(id).replaceChildren(...rows.map((row) => new Option(row.label, row.id)));
  if (rows.some((row) => row.id === previous)) $(id).value = previous;
}
function selected() {
  return {
    harness: $("harness").value,
    actor: $("actor").value,
    advisor: $("advisor").value,
  };
}
function status(message) {
  $("message-status").textContent = message;
}
function supportsActor(harness, actorId) {
  return !harness.actor_prefixes || actorId === harness.offline_actor ||
    harness.actor_prefixes.some((prefix) => actorId.startsWith(prefix));
}
function advisorOptions() {
  const actor = $("actor").value;
  options("harness", state.user.catalog.harnesses.filter((h) => supportsActor(h, actor)));
  options(
    "advisor",
    state.user.catalog.advisors.filter(
      (v) => actor === "offline-scripted" || v.id !== "demo",
    ),
  );
}
$("actor").onchange = advisorOptions;
async function refresh() {
  state.user = await api("/api/me");
  $("login-screen").hidden = true;
  $("workspace").hidden = false;
  $("who").textContent = state.user.name;
  $("avatar").textContent = state.user.name[0].toUpperCase();
  const { catalog, chats } = state.user;
  options("actor", catalog.actors);
  if (
    state.chat &&
    catalog.actors.some((actor) => actor.id === state.chat.actor)
  ) {
    $("actor").value = state.chat.actor;
  }
  advisorOptions();
  $("local-label").textContent =
    catalog.actors.length === 1 && catalog.actors[0].id === "offline-scripted"
      ? "Локальное демо"
      : "";
  $("mini-progress").replaceChildren(
    ...catalog.harnesses.map((h) => {
      const combinations = catalog.actors.filter((actor) => supportsActor(h, actor.id)).flatMap((actor) =>
        catalog.advisors
          .filter((v) => actor.id === "offline-scripted" || v.id !== "demo")
          .map((v) => [actor.id, v.id]),
      );
      const count = combinations.reduce(
        (total, [actor, advisor]) =>
          total +
          Math.min(
            5,
            Math.max(
              0,
              ...chats
                .filter(
                  (c) =>
                    c.harness === h.id &&
                    c.actor === actor &&
                    c.advisor === advisor,
                )
                .map((c) => c.completed),
            ),
          ),
        0,
      );
      const target = combinations.length * 5;
      const item = el("div", undefined, "mini-item"),
        label = el("p");
      label.append(el("span", h.label), el("span", count + "/" + target));
      const bar = el("div", undefined, "bar"),
        fill = el("i");
      fill.style.width = (target ? (count / target) * 100 : 0) + "%";
      bar.append(fill);
      item.append(label, bar);
      return item;
    }),
  );
  const list = $("chat-list");
  list.replaceChildren();
  if (!chats.length)
    list.append(el("p", "Здесь появятся ваши диалоги.", "empty-list"));
  for (const chat of chats) {
    const b = el("button", chat.title || "Новый диалог");
    b.classList.toggle("active", chat.id === state.chat?.id);
    b.disabled = state.busy;
    b.onclick = () => selectChat(chat.id);
    list.append(b);
  }
}
function tags(old = {}) {
  const area = $("tags");
  area.replaceChildren();
  for (const side of ["a", "b"]) {
    const d = el("div", undefined, "tag-group");
    d.append(el("strong", "Вариант " + (side === "a" ? "А" : "Б")));
    for (const [key, title] of Object.entries(state.user.catalog.issues)) {
      const label = el("label");
      const field = el("input");
      field.type = "checkbox";
      field.dataset.side = side;
      field.value = key;
      field.checked = (old[side] || []).includes(key);
      label.append(field, document.createTextNode(title));
      d.append(label);
    }
    area.append(d);
  }
}
function updateChips() {
  $("chips").replaceChildren(
    ...state.files.map((file, index) => {
      const b = el("button", file.name + " ×", "chip");
      b.type = "button";
      b.onclick = () => {
        state.files.splice(index, 1);
        state.request = null;
        updateChips();
      };
      return b;
    }),
  );
  $("files").value = "";
}
function show() {
  clearTimeout(state.polling);
  const chat = state.chat,
    turns = chat?.turns || [],
    last = turns.at(-1);
  const n = turns.filter((t) => t.status === "done").length;
  const pending = last && last.status !== "done";
  for (const key of ["actor", "harness", "advisor"]) {
    if (key === "harness") advisorOptions();
    if (chat) {
      if (![...$(key).options].some((o) => o.value === chat[key]))
        $(key).add(new Option(chat[key] + " · недоступно", chat[key]));
      $(key).value = chat[key];
    }
    $(key).disabled = Boolean(chat) || state.busy;
  }
  $("counter").replaceChildren(
    el("strong", String(n)),
    document.createTextNode(" / 10"),
  );
  $("new-chat").disabled = state.busy;
  $("send").disabled = state.busy || n === 10 || Boolean(pending);
  $("message").disabled = $("files").disabled = $("send").disabled;
  for (const side of ["a", "b"]) {
    const panel = $("arm-" + side);
    panel.replaceChildren();
    if (!turns.length)
      panel.append(el("div", "Здесь появится ответ агента", "empty-thread"));
    for (const turn of turns) {
      const user = el("div", undefined, "turn-line user");
      user.append(
        el("b", "Вы · " + turn.seq),
        document.createTextNode(turn.message),
      );
      for (const name of turn.files) user.append(el("small", "\n" + name));
      const answer = el("div", undefined, "turn-line");
      if (turn.status === "done") {
        // The server emits escaped Markdown HTML from markdown-it with raw HTML disabled.
        answer.innerHTML = turn[side];
        for (const math of answer.querySelectorAll(".math")) {
          if (window.katex)
            window.katex.render(math.textContent, math, {
              displayMode: math.classList.contains("block"),
              throwOnError: false,
              trust: false,
              maxExpand: 500,
              output: "htmlAndMathml",
            });
        }
      } else
        answer.textContent =
          turn.status === "running" ? "Формируется ответ…" : "Ожидает повтора";
      panel.append(user, answer);
    }
    panel.scrollTop = panel.scrollHeight;
  }
  $("vote-box").hidden = n < 5 || Boolean(pending);
  if (n >= 5 && !pending) {
    const vote = chat.votes.find((v) => v.seq === n);
    for (const r of document.querySelectorAll('input[name="winner"]'))
      r.checked = r.value === vote?.winner;
    $("vote-note").value = vote?.note || "";
    tags(vote?.tags);
    $("vote-submit").textContent = vote
      ? "Обновить оценку"
      : "Сохранить оценку";
  }
  if (pending && !state.busy) {
    if (last.status === "retry") {
      status(last.error || "Запрос был прерван.");
      const retry = el("button", "Повторить");
      retry.onclick = () => resume(last.request_id);
      $("message-status").append(retry);
    } else {
      status("Оба варианта готовят ответы…");
      state.polling = setTimeout(() => selectChat(chat.id, true), 2500);
    }
  } else if (!state.busy)
    status(
      n === 10 ? "Достигнут лимит диалога. Сохраните итоговую оценку." : "",
    );
}
async function selectChat(id, poll = false) {
  if (state.busy) return;
  try {
    const chat = await api("/api/chats/" + id);
    if (poll && state.chat?.id !== id) return;
    state.chat = chat;
    if (!poll) {
      state.files = [];
      updateChips();
      $("message").value = "";
      state.request = null;
    }
    $("sidebar").classList.remove("open");
    await refresh();
    show();
  } catch (e) {
    status(e.message);
  }
}
async function startup() {
  try {
    await refresh();
    if (state.user.chats.length) await selectChat(state.user.chats[0].id);
    else show();
  } catch (e) {
    if (e.status !== 401) $("login-error").textContent = e.message;
  }
}
$("login-form").onsubmit = async (event) => {
  event.preventDefault();
  $("login-error").textContent = "";
  const btn = event.submitter;
  btn.disabled = true;
  try {
    const { recovery } = await api("/api/login", {
      name: $("username").value,
      recovery: $("recovery").value,
      consent: $("consent").checked,
    });
    $("recovery").value = "";
    await startup();
    if (recovery)
      modal(
        "Ваш код восстановления",
        el(
          "p",
          "Сохраните код для входа с другого устройства или после выхода. На этом устройстве диалоги останутся доступны по сеансовому cookie.",
          "sub",
        ),
        el("code", recovery),
      );
  } catch (e) {
    $("login-error").textContent = e.message;
    if (e.status === 401) $("recover").open = true;
  } finally {
    btn.disabled = false;
  }
};
$("logout").onclick = async () => {
  try {
    await api("/api/logout", {});
    location.reload();
  } catch (e) {
    status(e.message);
  }
};
$("new-chat").onclick = async () => {
  if (state.busy) return;
  state.chat = null;
  state.request = null;
  state.files = [];
  updateChips();
  $("message").value = "";
  $("sidebar").classList.remove("open");
  await refresh();
  show();
  $("message").focus();
};
$("menu").onclick = () => $("sidebar").classList.toggle("open");
$("progress-open").onclick = () => {
  const rows = [];
  const { catalog, chats } = state.user;
  for (const actor of catalog.actors)
    for (const h of catalog.harnesses)
      for (const v of catalog.advisors) {
        if (!supportsActor(h, actor.id) || (actor.id !== "offline-scripted" && v.id === "demo")) continue;
        const matches = chats.filter(
          (c) =>
            c.actor === actor.id && c.harness === h.id && c.advisor === v.id,
        );
        const max = Math.max(0, ...matches.map((c) => c.completed));
        const d = el("div", undefined, "progress-item");
        const title = el("p");
        title.append(
          el(
            "span",
            [actor.label, h.label, v.label].join(" · "),
            "progress-case",
          ),
          el(
            "b",
            Math.min(max, 5) +
              "/5" +
              (matches.some((c) => c.ratings > 0) ? " · оценено" : ""),
          ),
        );
        const bar = el("div", undefined, "bar"),
          fill = el("i");
        fill.style.width = Math.min(max * 20, 100) + "%";
        bar.append(fill);
        d.append(title, bar);
        rows.push(d);
      }
  modal(
    "Мой прогресс",
    el(
      "p",
      "Для каждой конфигурации учитывается самый длинный диалог. Цель: пять запросов подряд и оценка пары.",
      "sub",
    ),
    ...rows,
  );
};
$("message").oninput = () => (state.request = null);
$("message").onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("send").disabled)
    $("composer").requestSubmit();
};
$("files").onchange = () => {
  const next = [...state.files, ...$("files").files];
  if (next.length > 2 || next.some((f) => f.size > 3 * 1024 * 1024))
    status("Можно добавить до двух файлов по 3 МБ.");
  else {
    state.files = next;
    state.request = null;
    status("");
  }
  updateChips();
};
function encoded(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onerror = () => reject(new Error("Не удалось прочитать файл."));
    r.onload = () => resolve({ name: file.name, body: r.result.split(",")[1] });
    r.readAsDataURL(file);
  });
}
async function resume(id) {
  if (state.busy) return;
  state.busy = true;
  show();
  status("Повторяем недостающий ответ…");
  try {
    state.chat = await api(
      "/api/chats/" + state.chat.id + "/turns/" + id + "/retry",
      {},
    );
  } catch (e) {
    state.busy = false;
    show();
    status(e.message);
    return;
  }
  state.busy = false;
  await refresh();
  show();
}
$("composer").onsubmit = async (event) => {
  event.preventDefault();
  if (state.busy) return;
  const message = $("message").value.trim(),
    cfg = selected();
  if (!message && !state.files.length) {
    status("Напишите запрос или приложите файл.");
    return;
  }
  state.busy = true;
  show();
  status("Оба варианта готовят ответы…");
  try {
    if (!state.chat) {
      const { id } = await api("/api/chats", cfg);
      state.chat = { id, ...cfg, turns: [], votes: [] };
    }
    if (!state.request)
      state.request = Array.from(
        crypto.getRandomValues(new Uint32Array(4)),
        (x) => x.toString(16).padStart(8, "0"),
      ).join("");
    state.chat = await api("/api/chats/" + state.chat.id + "/turns", {
      request_id: state.request,
      message,
      files: await Promise.all(state.files.map(encoded)),
    });
    $("message").value = "";
    state.request = null;
    state.files = [];
    updateChips();
  } catch (e) {
    state.busy = false;
    if (state.chat) {
      try {
        state.chat = await api("/api/chats/" + state.chat.id);
      } catch {}
      if (state.chat.turns?.some((t) => t.request_id === state.request)) {
        $("message").value = "";
        state.files = [];
        updateChips();
        state.request = null;
        await refresh();
        show();
        return;
      }
    }
    show();
    status(e.message);
    return;
  }
  state.busy = false;
  await refresh();
  show();
};
$("vote-form").onsubmit = async (event) => {
  event.preventDefault();
  const winner = document.querySelector('input[name="winner"]:checked');
  if (!winner || state.busy) return;
  const flags = { a: [], b: [] };
  for (const field of $("tags").querySelectorAll("input:checked"))
    flags[field.dataset.side].push(field.value);
  try {
    await api("/api/chats/" + state.chat.id + "/votes", {
      seq: state.chat.turns.length,
      winner: winner.value,
      tags: flags,
      note: $("vote-note").value,
    });
    await selectChat(state.chat.id);
    status("Оценка сохранена.");
  } catch (e) {
    status(e.message);
  }
};
startup();
