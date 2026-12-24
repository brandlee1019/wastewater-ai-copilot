"use strict";
const chat = document.querySelector("#chat");
const statusLabel = document.querySelector("#status");
const send = document.querySelector("#send");
const question = document.querySelector("#question");
const initial = chat.firstElementChild.cloneNode(true);
const traces = new Map();
let socket;
let session = sessionStorage.getItem("copilot-session");

// The local Markdown parser escapes raw HTML and validates link schemes.
const markdown = window.markdownit?.({ html: false }).disable("image");

function add(tag, text, parent, className = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  parent.append(element);
  chat.scrollTop = chat.scrollHeight;
  return element;
}

function message(title, text, kind = "") {
  chat.querySelector(".welcome")?.remove();
  const card = add("article", "", chat, "message " + kind);
  add("strong", title, card);
  const content = typeof text === "string" ? text : JSON.stringify(text);
  if (kind === "assistant" && markdown) {
    const body = add("div", "", card, "markdown");
    body.innerHTML = markdown.render(content);
    chat.scrollTop = chat.scrollHeight;
  } else {
    add("p", content, card);
  }
}

function handle(event, connection) {
  switch (event.type) {
    case "ready":
      statusLabel.textContent = event.model;
      session = event.session;
      sessionStorage.setItem("copilot-session", session);
      send.disabled = event.recovering;
      break;
    case "call": {
      const card = add("details", "", chat, "trace");
      const summary = add("summary", (event.name ?? "工具") + " · 请求", card);
      add("pre", JSON.stringify(event.args, null, 2), card);
      traces.set(event.id, { card, summary });
      break;
    }
    case "result": {
      const trace = traces.get(event.id);
      if (trace) {
        trace.summary.textContent = (event.name ?? "工具") +
          (event.status === "error" ? " · 未成功" : " · 已返回");
        add("pre", event.text, trace.card);
      }
      break;
    }
    case "approval": {
      const card = add("section", "", chat, "approval");
      add("strong", "等待审批 · 模拟写入", card);
      add("pre", JSON.stringify({ tool: event.request.tool, args: event.request.args }, null, 2), card);
      for (const approved of [true, false]) {
        const button = add("button", approved ? "批准模拟写入" : "拒绝", card, approved ? "primary" : "");
        button.addEventListener("click", () => {
          if (connection.readyState !== WebSocket.OPEN) return;
          connection.send(JSON.stringify({ type: "decision", id: event.request.approval_id, approved }));
          card.querySelectorAll("button").forEach(item => { item.disabled = true; });
          add("p", approved ? "已批准模拟写入" : "已拒绝", card);
          statusLabel.textContent = "正在处理";
        });
      }
      statusLabel.textContent = "等待审批";
      break;
    }
    case "answer":
      message("工艺助手", event.text, "assistant");
      statusLabel.textContent = "就绪";
      send.disabled = false;
      question.focus();
      break;
    case "invalid":
      message("请检查输入", event.text, "error");
      send.disabled = false;
      statusLabel.textContent = "就绪";
      break;
    case "error":
      message("连接提示", event.text, "error");
      break;
  }
}

function connect() {
  socket?.close();
  traces.clear();
  chat.replaceChildren(initial.cloneNode(true));
  send.disabled = true;
  statusLabel.textContent = "正在连接";
  const suffix = session ? "?session=" + encodeURIComponent(session) : "";
  const connection = new WebSocket("ws://" + location.host + "/chat" + suffix);
  socket = connection;
  connection.addEventListener("message", e => {
    if (socket === connection) handle(JSON.parse(e.data), connection);
  });
  connection.addEventListener("close", event => {
    if (socket !== connection) return;
    const retry = session && [1001, 1006, 1012, 1013].includes(event.code);
    statusLabel.textContent = retry ? "连接中断 · 正在重连" : "已断开 · 可刷新页面";
    if (retry) setTimeout(() => { if (socket === connection) connect(); }, 1500);
    send.disabled = true;
    chat.querySelectorAll(".approval button").forEach(item => { item.disabled = true; });
  });
}

document.querySelectorAll(".example").forEach(button => button.addEventListener("click", () => {
  question.value = button.dataset.question;
  question.focus();
}));
document.querySelector("#reset").addEventListener("click", () => {
  session = null;
  sessionStorage.removeItem("copilot-session");
  connect();
});
document.querySelector("#composer").addEventListener("submit", event => {
  event.preventDefault();
  if (send.disabled || socket.readyState !== WebSocket.OPEN || !question.value.trim()) return;
  const text = question.value.trim();
  message("你", text, "user");
  socket.send(JSON.stringify({ question: text }));
  question.value = "";
  send.disabled = true;
  statusLabel.textContent = "正在处理";
});
connect();
