"""The script of the audit page that downloads each chart as a PNG or SVG image (internal)."""
from __future__ import annotations

__all__ = ["SCRIPT"]

# The charts are inline SVG styled by the page's style sheet, so the script copies the computed style of every
# element into the copy it saves, adds the page background and the chart's HTML legend, and draws the result on
# a canvas for PNG files (at three times the size on screen).
SCRIPT = """
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var PROPS = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "stroke-linejoin",
               "stroke-opacity", "opacity", "font-family", "font-size", "font-weight", "font-variant-numeric",
               "text-anchor", "dominant-baseline"];
  var SCALE = 3, LEFT = 16;

  function inlineStyles(source, target) {
    var style = getComputedStyle(source), text = "";
    for (var i = 0; i < PROPS.length; i++) {
      var value = style.getPropertyValue(PROPS[i]);
      if (value) text += PROPS[i] + ":" + value + ";";
    }
    target.setAttribute("style", text);
    for (var k = 0; k < source.children.length; k++) inlineStyles(source.children[k], target.children[k]);
  }

  function element(name, attributes) {
    var node = document.createElementNS(NS, name);
    for (var key in attributes) node.setAttribute(key, attributes[key]);
    return node;
  }

  function swatch(key, x, y) {
    var icon = key.querySelector("i"), style = getComputedStyle(icon), classes = icon.classList;
    if (classes.contains("dash"))
      return element("line", {x1: x, x2: x + 12, y1: y - 4, y2: y - 4, stroke: style.borderTopColor,
                              "stroke-width": 2, "stroke-dasharray": "4 3"});
    if (classes.contains("solid"))
      return element("rect", {x: x + 4, y: y - 10, width: 3, height: 12, rx: 1, fill: style.backgroundColor});
    return element("circle", {cx: x + 5, cy: y - 4, r: 5, fill: style.backgroundColor});
  }

  function addLegend(figure, clone, width, height) {
    var keys = figure.querySelectorAll(".legend .key");
    if (!keys.length) return height;
    var page = getComputedStyle(document.body), x = LEFT, y = height + 16;
    for (var i = 0; i < keys.length; i++) {
      var label = keys[i].textContent, room = 30 + 7.5 * label.length;
      if (x + room > width && x > LEFT) { x = LEFT; y += 20; }
      var text = element("text", {x: x + 18, y: y, style: "fill:" + page.color + ";font-family:" + page.fontFamily
                                                           + ";font-size:13px"});
      text.textContent = label;
      clone.appendChild(swatch(keys[i], x, y)); clone.appendChild(text);
      x += room;
    }
    return y + 10;
  }

  function exportChart(figure) {
    var svg = figure.querySelector("svg.chart"), clone = svg.cloneNode(true);
    inlineStyles(svg, clone);
    var box = svg.viewBox.baseVal, width = box.width, height = addLegend(figure, clone, box.width, box.height);
    var background = element("rect", {width: "100%", height: "100%",
                                      fill: getComputedStyle(document.body).backgroundColor});
    clone.insertBefore(background, clone.firstChild);
    clone.setAttribute("xmlns", NS);
    clone.setAttribute("viewBox", "0 0 " + width + " " + height);
    clone.setAttribute("width", width); clone.setAttribute("height", height);
    clone.removeAttribute("class");
    return {text: new XMLSerializer().serializeToString(clone), width: width, height: height};
  }

  function save(blob, name) {
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob); link.download = name;
    document.body.appendChild(link); link.click();
    setTimeout(function () { URL.revokeObjectURL(link.href); link.remove(); }, 1000);
  }

  document.addEventListener("click", function (event) {
    var button = event.target.closest ? event.target.closest(".dl button") : null;
    if (!button) return;
    var figure = button.closest(".fig"), name = figure.getAttribute("data-name") || "chart";
    var chart = exportChart(figure);
    if (button.getAttribute("data-format") === "svg") {
      save(new Blob([chart.text], {type: "image/svg+xml"}), name + ".svg");
      return;
    }
    var image = new Image();
    image.onload = function () {
      var canvas = document.createElement("canvas");
      canvas.width = Math.round(chart.width * SCALE); canvas.height = Math.round(chart.height * SCALE);
      var context = canvas.getContext("2d");
      context.scale(SCALE, SCALE);
      context.drawImage(image, 0, 0, chart.width, chart.height);
      canvas.toBlob(function (blob) { save(blob, name + ".png"); }, "image/png");
    };
    image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(chart.text);
  });
})();
"""
