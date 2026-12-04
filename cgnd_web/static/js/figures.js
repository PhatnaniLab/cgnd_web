// Draw figures (img[data-src]) with the options they use (data-uses names select[data-param]s),
// redrawing when an option changes; choices are remembered across genes.
const selects = document.querySelectorAll('select[data-param]');

function draw() {
  document.querySelectorAll('img[data-src]').forEach(img => {
    const params = img.dataset.uses.split(' ').map(p =>
      p + '=' + encodeURIComponent(document.querySelector(`select[data-param="${p}"]`).value));
    img.src = img.dataset.src + '&' + params.join('&');  // unchanged src: no refetch
  });
}

selects.forEach(select => {
  const saved = localStorage.getItem(select.dataset.param);
  if (Array.from(select.options).some(o => o.value === saved)) select.value = saved;
  select.addEventListener('change', () => {
    localStorage.setItem(select.dataset.param, select.value);
    draw();
  });
});
draw();
