const form = document.getElementById("form");
const photo = document.getElementById("photo");
const preview = document.getElementById("preview");
const result = document.getElementById("result");
let previousURL;
form.addEventListener("submit", (event) => event.preventDefault());
photo.addEventListener("change", async () => {
    const file = photo.files[0];
    if (!file) return;
    if (previousURL) URL.revokeObjectURL(previousURL);
    preview.hidden = true;
    if (file.size > 8 * 1024 * 1024) {
        result.textContent = "Размер фото не должен превышать 8 МБ.";
        return;
    }
    previousURL = URL.createObjectURL(file);
    preview.src = previousURL;
    preview.hidden = false;
    const data = new FormData(form);
    photo.disabled = true;
    result.textContent = "Обработка фото…";
    try {
        const response = await fetch(form.action, {method: "POST", body: data});
        const payload = await response.json();
        result.textContent = response.ok ? "Результат: " + payload.label : payload.error;
    } catch {
        result.textContent = "Нет соединения с локальным приложением.";
    } finally {
        photo.disabled = false;
    }
});
