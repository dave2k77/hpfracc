// Arithmatex protects TeX from Markdown; MathJax typesets those wrappers on page load.
// navigation.instant is deliberately disabled so each page navigation starts MathJax cleanly.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};
