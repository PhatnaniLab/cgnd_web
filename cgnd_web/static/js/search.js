// Fill the search box's datalist with matching gene symbols as the user types.
const input = document.querySelector('.search input');
const list = document.getElementById('genes');
let timer;

input.addEventListener('input', () => {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const q = input.value.trim();
    if (q.length < 2) return;
    const { symbols } = await (await fetch('/api/suggest?q=' + encodeURIComponent(q))).json();
    list.replaceChildren(...symbols.map(s => new Option(s)));
  }, 150);
});
