(() => {
  const review = document.querySelector(".review");
  if (!review) return;
  const viewport = review.querySelector(".viewport");
  const caption = review.querySelector(".scan-caption");
  const contourCaption = Array.from(caption.childNodes);
  const contours = viewport.querySelector(".contours");
  const original = viewport.querySelector(".original");
  const heatmap = viewport.querySelector(".overlay");
  const views = review.querySelectorAll("[data-view]");
  let zoom = 1;

  for (const button of views) {
    button.onclick = () => {
      for (const view of views) view.setAttribute("aria-pressed", String(view === button));
      const mode = button.dataset.view;
      original.hidden = mode === "overlay";
      heatmap.hidden = mode !== "overlay";
      if (contours) contours.hidden = mode !== "contours";
      if (mode === "contours") caption.replaceChildren(...contourCaption);
      else caption.textContent = mode === "overlay" ? heatmap.alt : original.alt;
    };
  }

  const controls = review.querySelectorAll("[data-zoom]");
  for (const button of controls) {
    button.onclick = () => {
      zoom += Number(button.dataset.zoom) * 0.5;
      viewport.style.setProperty("--zoom", zoom);
      controls[0].disabled = zoom >= 3;
      controls[1].disabled = zoom <= 1;
      viewport.scrollLeft = (viewport.scrollWidth - viewport.clientWidth) / 2;
      viewport.scrollTop = (viewport.scrollHeight - viewport.clientHeight) / 2;
    };
  }
  const download = document.querySelector(".actions a");
  download.onclick = () => {
    download.href = "data:application/json;base64," + download.dataset.report;
  };
  document.querySelector(".actions .print").onclick = () => window.print();
})();
