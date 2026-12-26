// Sets the colour theme before the first paint, so a dark screen never flashes
// white. A separate file rather than an inline script because the desktop
// build's content policy refuses inline ones.
(function () {
  var root = document.documentElement;
  var choice = null;
  try {
    choice = window.localStorage.getItem("neutron.theme");
    if (window.localStorage.getItem("neutron.colourblind") === "1")
      root.setAttribute("data-colourblind", "true");
  } catch {
    // Storage is blocked in some private windows. The system theme still works.
  }
  var dark =
    choice === "dark" ||
    (choice !== "light" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  root.setAttribute("data-theme", dark ? "dark" : "light");
})();
