// The set select shows only that set's modules in the module select (values '<set>:<module>'), which drives the
// spatial and enrichment figures; Previous / Next page through the module's terms N at a time.
// Runs after figures.js, which has restored the selects and drawn.
const moduleSet = document.getElementById('module-set');
const moduleSelect = document.querySelector('[data-param="module"]');
const allModules = Array.from(moduleSelect.options);
const enrichment = document.getElementById('enrichment');
const offset = enrichment.querySelector('[data-param="offset"]');
const perPage = enrichment.querySelector('[data-param="n"]');
const [prev, next] = enrichment.querySelectorAll('.pager button');
const status = enrichment.querySelector('.pager span');
const FILTERS = ['module', 'source', 'max_size'];  // what the number of terms depends on
let total = 0, counting = 0;

function showSet() {
  const current = moduleSelect.value;
  const options = allModules.filter(o => o.dataset.set === moduleSet.value);
  moduleSelect.replaceChildren(...options);
  // set explicitly: Chrome selects the last option re-inserted, not the set's first (lowest) module
  moduleSelect.value = options.some(o => o.value === current) ? current : options[0].value;
  if (moduleSelect.value !== current) moduleSelect.dispatchEvent(new Event('change', { bubbles: true }));
}

async function count() {
  const mine = ++counting;  // only the latest answer counts if choices change quickly
  const params = FILTERS.map(p =>
    p + '=' + encodeURIComponent(document.querySelector(`[data-param="${p}"]`).value));
  const { total: t } = await (await fetch('/modules/enrichment.json?' + params.join('&'))).json();
  if (mine === counting) { total = t; pager(); }
}

function pager() {
  const first = +offset.value, size = +perPage.value;
  prev.disabled = first === 0;
  next.disabled = first + size >= total;
  status.textContent = total ? `Terms ${first + 1}–${Math.min(first + size, total)} of ${total}` : 'No terms';
}

function page(step) {
  offset.value = Math.max(0, +offset.value + step * +perPage.value);
  draw();
  pager();
}

// A new module or enrichment choice starts again at the first page: reset in the capture phase, before
// figures.js redraws; recount after. Other choices (colormap) leave the page alone.
const pages = e => [...FILTERS, 'n'].includes(e.target.dataset.param);
document.addEventListener('change', e => { if (pages(e)) offset.value = 0; }, true);
document.addEventListener('change', e => { if (pages(e)) FILTERS.includes(e.target.dataset.param) ? count() : pager(); });
prev.addEventListener('click', () => page(-1));
next.addEventListener('click', () => page(1));
moduleSet.value = moduleSelect.selectedOptions[0].dataset.set;
moduleSet.addEventListener('change', showSet);
showSet();
count();
