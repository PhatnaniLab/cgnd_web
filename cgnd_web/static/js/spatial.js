// Draw the spatial figure with the chosen counts colormap, remembered across genes.
const select = document.getElementById('cmap');
const img = document.getElementById('spatial');
const names = Array.from(select.options, o => o.text);

function show(cmap) {
  select.value = cmap;
  img.src = img.dataset.src + '?cmap=' + encodeURIComponent(cmap);
}

select.addEventListener('change', () => {
  localStorage.setItem('cmap', select.value);
  show(select.value);
});

const saved = localStorage.getItem('cmap');
show(names.includes(saved) ? saved : select.value);
