// Draw figures (img[data-src]) with the options they use (data-uses names [data-param]s: selects, radio buttons, or
// inputs that other scripts set before calling draw()), redrawing when a choice changes; choices are remembered.
// Links with data-src (the gene PDF) get the same options in their href. Elements with data-show="param=value" show
// only while that param has that value (hidden lazy images load when first shown).
const choices = document.querySelectorAll('select[data-param], input[type=radio][data-param]');

// a param's value: the checked radio button's, else its select's or input's
const value = param => (document.querySelector(`[data-param="${param}"]:checked`) ||
                        document.querySelector(`[data-param="${param}"]`)).value;

function draw() {
  document.querySelectorAll('[data-show]').forEach(el => {
    const [param, shown] = el.dataset.show.split('=');
    el.hidden = value(param) !== shown;
  });
  document.querySelectorAll('[data-src]').forEach(el => {
    const params = el.dataset.uses.split(' ').map(p => p + '=' + encodeURIComponent(value(p)));
    el[el.tagName === 'A' ? 'href' : 'src'] = el.dataset.src + '&' + params.join('&');  // unchanged src: no refetch
  });
}

choices.forEach(el => {
  const saved = localStorage.getItem(el.dataset.param);
  if (el.type === 'radio') {
    if (el.value === saved) el.checked = true;
  } else if (Array.from(el.options).some(o => o.value === saved)) {
    el.value = saved;
  }
  el.addEventListener('change', () => {  // radio buttons: fired by the one checked
    localStorage.setItem(el.dataset.param, el.value);
    draw();
  });
});
draw();
