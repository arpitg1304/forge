const navBar = document.querySelector(".site-nav");
const toggle = document.createElement("button");
toggle.textContent = "Menu ☰";
toggle.setAttribute("aria-expanded", "false");
navBar.firstElementChild.after(toggle);
toggle.onclick = () => {
  const open = navBar.classList.toggle("expanded");
  toggle.textContent = open ? "Close ×" : "Menu ☰";
  toggle.setAttribute("aria-expanded", open);
};
navBar.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && navBar.classList.contains("expanded")) {
    toggle.click();
    toggle.focus();
  }
});
