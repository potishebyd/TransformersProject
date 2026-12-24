# День 1. Токенизация

# Задача 1. Импорт библиотек
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

# Задача 2. Загрузка токенизатора
model_name = "distilbert-base-uncased"
# DistilBERT использует только ID токенов и маску внимания.
tokenizer = AutoTokenizer.from_pretrained(
    model_name, model_input_names=["input_ids", "attention_mask"]
)

print(tokenizer.vocab_size)
print(tokenizer.model_max_length)

# Задача 3. Токенизация текста
text = "This movie was absolutely amazing!"
tokens = tokenizer(text)
print(tokens)

input_ids = tokens["input_ids"]
print(f"Количество токенов: {len(input_ids)}")

decoded = tokenizer.decode(input_ids)
print(f"Декодировано: {decoded}")

print()


# Задача 4. Работа с батчами
def tokenize_texts(texts, max_length=128, tokenizer=tokenizer):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


texts = [
    "This movie was great!",
    "Terrible movie, waste of time.",
]

tokens = tokenize_texts(texts)
print (f'Токены: {tokens}')
print(f'Shape: {tokens["input_ids"].shape}')
print(f'Attention mask:\n{tokens["attention_mask"]}')

# Задача 5. Специальные токены
print(f"CLS token: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})")
print(f"SEP token: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})")
print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")

single = tokenizer(text, return_tensors="pt")
print(f'Input IDs: {single["input_ids"]}')
print(f'Decoded: {tokenizer.decode(single["input_ids"][0])}')
print()

# Задача 6. Функция explain_tokenization
def explain_tokenization(text, tokenizer):
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.convert_tokens_to_ids(tokens)
    print(f"Исходный текст: {text}")
    print(f"Токены: {tokens}")
    print(f"IDs: {ids}")
    print(f"Количество: {len(tokens)}")


explain_tokenization("Transformers are unwatchable !", tokenizer)


# День 2. Получение эмбеддингов

# Задача 1. Загрузка модели
model = AutoModel.from_pretrained(model_name)
model.eval()
print(model)

# Задача 2. Скрытые состояния одного текста
text = "This movie was absolutely amazing!"
tokens = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    outputs = model(**tokens)

print(type(outputs))
print(outputs.last_hidden_state.shape)

# Берём первый токен [CLS] каждого текста и все 768 его значений.
cls_embedding = outputs.last_hidden_state[:, 0, :]
print(f"CLS embedding shape: {cls_embedding.shape}")
print(f"CLS embedding: {cls_embedding[0][:5]}...")


# Задача 3. Получение эмбеддингов по батчам
def get_embeddings(texts, tokenizer, model, batch_size=32):
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        tokens = tokenize_texts(batch_texts, tokenizer=tokenizer)

        with torch.no_grad():
            outputs = model(**tokens)

        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


# Задача 4. Тестирование на нескольких текстах
texts = [
    "This movie was absolutely amazing!",
    "Terrible movie, waste of time.",
    "Pretty good, I liked it.",
    "Boring and too long.",
]

embeddings = get_embeddings(texts, tokenizer, model)
print(f"Embeddings shape: {embeddings.shape}")
print("Ожидается: (4, 768) для DistilBERT")


# Задача 5. Косинусное сходство текстов
def similarity(text1, text2, tokenizer, model):
    emb = get_embeddings([text1, text2], tokenizer, model)
    return cosine_similarity(emb[0:1], emb[1:2])[0, 0]


sim1 = similarity("Great movie!", "Amazing film!", tokenizer, model)
sim2 = similarity("Great movie!", "Terrible film!", tokenizer, model)

print(f"Сходство похожих: {sim1:.3f}")
print(f"Сходство разных: {sim2:.3f}")


# День 3. Матрицы внимания

# Задача 1. Используем модель из дня 2. Режим eager даёт доступ к весам внимания.
model.set_attn_implementation("eager")
text = "The amazing movie won many awards"
tokens = tokenizer(text, return_tensors="pt")

# Задача 2. Получение весов внимания
with torch.no_grad():
    outputs = model(**tokens, output_attentions=True)

print(type(outputs.attentions))
print(f"Количество слоёв: {len(outputs.attentions)}")
attention = outputs.attentions[0]
print(f"Форма attention для слоя 0: {attention.shape}")

# Первый текст, первая голова. Строки — запросы, столбцы — ключи.
attn_single = attention[0, 0]
print(f"Форма матрицы одной головы: {attn_single.shape}")


# Задача 3. Визуализация внимания
plot_dir = Path(__file__).parent / "attention"
plot_dir.mkdir(exist_ok=True)


def visualize_attention(tokens, attention, layer=0, head=0, name="awards", show=False):
    attn = attention[layer][0, head].cpu().numpy()
    token_list = tokenizer.convert_ids_to_tokens(tokens["input_ids"][0].tolist())

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        attn * 100,
        xticklabels=token_list,
        yticklabels=token_list,
        cmap="viridis",
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".1f",
        annot_kws={"fontsize": 9},
        cbar_kws={"label": "Вес внимания, %"},
        ax=ax,
    )
    ax.set_title(f"DistilBERT · Слой {layer} · Голова {head}", pad=16, fontsize=16)
    ax.set_xlabel("Ключи (Keys) — на какие токены направлено внимание")
    ax.set_ylabel("Запросы (Queries) — какой токен обрабатывается")
    ax.tick_params(axis="x", labelrotation=35)
    ax.tick_params(axis="y", labelrotation=0)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{name}_layer{layer}_head{head}.png", dpi=150)
    if not show:
        plt.close(fig)


# Задача 4. Сравниваем одну голову в трёх слоях
for layer in [0, 3, 5]:
    visualize_attention(tokens, outputs.attentions, layer=layer, head=0)
    matrix = outputs.attentions[layer][0, 0]
    # Для каждого запроса берём самый большой вес, затем усредняем по строкам.
    mean_max = matrix.max(dim=1).values.mean()
    print(f"Слой {layer}, голова 0 — средний максимум по строкам: {mean_max:.1%}")

# Задача 5. Остальные головы первого слоя (голову 0 уже сохранили)
num_heads = attention.shape[1]
for head in range(1, num_heads):
    visualize_attention(tokens, outputs.attentions, layer=0, head=head)

# Задача 6. Куда направлено внимание при обработке слова terrible?
text = "This movie was absolutely terrible and I hated it"
tokens = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    outputs = model(**tokens, output_attentions=True)

token_list = tokenizer.convert_ids_to_tokens(tokens["input_ids"][0].tolist())
row = token_list.index("terrible")
weights = outputs.attentions[5][0, 0, row]
for token, weight in zip(token_list, weights):
    print(f"terrible → {token}: {weight:.2%}")

# Все графики сохраняем в PNG, в окне показываем только последний.
visualize_attention(tokens, outputs.attentions, layer=5, head=0, name="terrible", show=True)


# День 4. Baseline без дообучения DistilBERT

# Задача 1. Проверяем токенизацию из дня 1
examples = ["Great movie!", "Terrible movie, waste of time."]
print("День 4. Токенизированный батч:")
print(tokenize_texts(examples))


# Задача 2. Используем модель в режиме eval и функцию из дня 2.
# В get_embeddings уже есть обработка батчей, torch.no_grad() и выбор [CLS].
def get_cls_embeddings(texts, batch_size=32):
    return get_embeddings(texts, tokenizer, model, batch_size=batch_size)


example_embeddings = get_cls_embeddings(examples)
print(f"Размерность CLS-эмбеддингов: {example_embeddings.shape}")
assert example_embeddings.shape == (len(examples), model.config.hidden_size)

# Задача 3. Логистическая регрессия на готовых эмбеддингах
# Из архива UCI взяли imdb_labelled.txt, убрали пробелы по краям и перевели в CSV.
# D. Kotzias (2015), https://doi.org/10.24432/C57604, https://creativecommons.org/licenses/by/4.0/
project_dir = Path(__file__).parent
df = pd.read_csv(project_dir / "imdb.csv")
df = df.drop_duplicates(subset="text")
texts = df["text"].tolist()
y = df["label"].tolist()

print(f"Извлекаем CLS-эмбеддинги для {len(texts)} предложений...")
X = get_cls_embeddings(texts)
# Одно разбиение для дней 4 и 5: каждому эмбеддингу соответствует исходный текст.
X_train, X_test, train_texts, val_texts, y_train, y_test = train_test_split(
    X, texts, y, test_size=0.2, stratify=y, random_state=42
)

# Обучаем только классификатор. Веса DistilBERT остаются прежними.
classifier = LogisticRegression(max_iter=1000)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

report = classification_report(y_test, y_pred, target_names=["negative", "positive"], digits=4)
f1 = f1_score(y_test, y_pred, average="macro")
results = (
    f"Baseline: {model_name} [CLS] + LogisticRegression\n"
    "IMDb, UCI Sentiment Labelled Sentences (D. Kotzias, 2015), без повторов\n"
    "https://doi.org/10.24432/C57604 · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/\n"
    f"Train: {len(y_train)}, test: {len(y_test)}, stratify=y, random_state=42\n\n"
    f"{report}\nMacro F1: {f1:.4f}\n"
)
print(results)
(project_dir / "baseline_results.txt").write_text(results, encoding="utf-8")

# День 5. Дообучение DistilBERT для классификации тональности

# Задача 1. Один элемент датасета — токены отзыва, маска и правильный класс.
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# Задача 2. Берём те же тексты и метки из imdb.csv, что и для baseline.
train_dataset = SentimentDataset(train_texts, y_train, tokenizer)
val_dataset = SentimentDataset(val_texts, y_test, tokenizer)

model_dir = project_dir / "fine_tuned_model"
# Если веса уже сохранены, переходим к сравнению без повторного обучения.
train_needed = not (model_dir / "model.safetensors").is_file()
if train_needed:
    # Задача 3. Загружаем DistilBERT с новой классификационной головой.
    torch.manual_seed(42)
    num_labels = len(set(y))
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    # Задача 4. Обновляем параметры и энкодера, и классификационной головы.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    sentiment_model.to(device)
    optimizer = AdamW(sentiment_model.parameters(), lr=2e-5)
    print(f"День 5. Устройство: {device}")


# Задача 5. Одна эпоха обучения
def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        # Последний батч может быть меньше остальных.
        total_loss += loss.item() * len(labels)

    return total_loss / len(dataloader.dataset)


# Задача 6. Проверка на отложенных данных без обновления весов
def evaluate(model, dataloader, device):
    model.eval()
    predictions = []
    true_labels = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().tolist())
            true_labels.extend(batch["labels"].tolist())

    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average="macro")
    return accuracy, f1


if train_needed:
    # Задача 7. Три прохода по обучающей выборке
    num_epochs = 3
    history = []
    for epoch in range(num_epochs):
        train_loss = train_epoch(sentiment_model, train_loader, optimizer, device)
        val_acc, val_f1 = evaluate(sentiment_model, val_loader, device)
        summary = (
            f"Epoch {epoch + 1}/{num_epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Accuracy: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}"
        )
        print(summary)
        history.append(summary)

    # Задача 8. Сохраняем модель последней эпохи, токенизатор и метрики.
    sentiment_model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    with (project_dir / "fine_tuned_results.txt").open("w", encoding="utf-8") as file:
        file.write(f"Final Validation F1: {val_f1:.4f}\n")
        file.write(f"Final Validation Accuracy: {val_acc:.4f}\n\n")
        file.write(f"{model_name} | IMDb | Train: {len(train_dataset)}, validation: {len(val_dataset)}\n")
        file.write("\n".join(history) + "\n")

# День 6. Инференс и сравнение моделей

# Задача 1. Загружаем модель дня 5. Классификатор дня 4 уже есть в памяти.
ft_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
ft_tokenizer = AutoTokenizer.from_pretrained(model_dir)
ft_model.eval()
baseline_model = classifier
baseline_vectorizer = get_cls_embeddings


# Задача 2. Предсказания дообученной модели
def predict_fine_tuned(texts, model, tokenizer, batch_size=16):
    """Вероятности идут в порядке классов 0 (negative), 1 (positive)."""
    if isinstance(texts, str):
        texts = [texts]
    model.eval()
    predictions = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch = tokenize_texts(batch_texts, tokenizer=tokenizer)
            outputs = model(**batch.to(model.device))
            probabilities = torch.softmax(outputs.logits, dim=1).cpu().numpy()
            for text, probs in zip(batch_texts, probabilities):
                predictions.append({
                    "text": text,
                    "prediction": int(probs.argmax()),
                    "probabilities": probs,
                    "confidence": float(probs.max()),
                })
    return predictions


# Задача 3. Предсказания baseline с необязательной очисткой текстов
def predict_baseline(texts, model, vectorizer, clean_func=None):
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return []
    if clean_func is not None:
        texts = [clean_func(text) for text in texts]

    # У нас признаки извлекает функция get_cls_embeddings. У векторизаторов
    # scikit-learn для этого есть метод transform.
    X = vectorizer.transform(texts) if hasattr(vectorizer, "transform") else vectorizer(texts)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    results = []
    for i, text in enumerate(texts):
        probs = probabilities[i] if probabilities is not None else None
        results.append({
            "text": text,
            "prediction": int(predictions[i]),
            "probabilities": probs,
            "confidence": float(probs.max()) if probs is not None else None,
        })
    return results


# Задача 4. Сравниваем ответы на пяти примерах без разметки.
example_texts = [
    "This movie was absolutely fantastic!",
    "Terrible, waste of my time.",
    "It was okay, nothing special.",
    "Best film I've seen this year!",
    "Boring and too long.",
]
preds_ft = predict_fine_tuned(example_texts, ft_model, ft_tokenizer)
preds_baseline = predict_baseline(example_texts, baseline_model, baseline_vectorizer)
print("\nВероятности классов в порядке [negative, positive]")
for ft, base in zip(preds_ft, preds_baseline):
    print(f'\nТекст: {ft["text"]}')
    print(f'Fine-tuned: {ft["prediction"]} (probs: {ft["probabilities"]})')
    print(f'Baseline: {base["prediction"]} (probs: {base["probabilities"]})')
    print(f'Совпадают: {ft["prediction"] == base["prediction"]}')

# Задача 5. Матрицы ошибок на отложенной выборке из дня 5.
test_texts, test_labels = val_texts, y_test
preds_ft_all = predict_fine_tuned(test_texts, ft_model, ft_tokenizer)
preds_baseline_all = predict_baseline(test_texts, baseline_model, baseline_vectorizer)
y_pred_ft = [p["prediction"] for p in preds_ft_all]
y_pred_base = [p["prediction"] for p in preds_baseline_all]

# Матрицы ошибок. Строки — настоящие классы, столбцы — предсказанные.
class_names = ["negative", "positive"]
cm_ft = confusion_matrix(test_labels, y_pred_ft, labels=[0, 1])
cm_base = confusion_matrix(test_labels, y_pred_base, labels=[0, 1])


def plot_confusion_matrix(ax, cm, title):
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", square=True, cbar=False,
        vmin=0, vmax=max(cm_base.max(), cm_ft.max()), annot_kws={"fontsize": 18},
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_title(title, fontsize=15, pad=12)
    ax.set_xlabel("Прогноз модели")
    ax.set_ylabel("Истинный класс")
    ax.tick_params(axis="y", labelrotation=0)


fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
plot_confusion_matrix(ax, cm_ft, "Матрица ошибок · Fine-tuned")
fig.savefig(project_dir / "confusion_matrix_finetuned.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
plot_confusion_matrix(axes[0], cm_base, "Baseline")
plot_confusion_matrix(axes[1], cm_ft, "Fine-tuned")
fig.savefig(project_dir / "confusion_matrix.png", dpi=150)

# Задача 6. Считаем метрики по предсказаниям на одних и тех же текстах.
report_ft = classification_report(test_labels, y_pred_ft, target_names=class_names, digits=4)
f1_ft = f1_score(test_labels, y_pred_ft, average="macro")
acc_ft = accuracy_score(test_labels, y_pred_ft)

report_base = classification_report(test_labels, y_pred_base, target_names=class_names, digits=4)
f1_base = f1_score(test_labels, y_pred_base, average="macro")
acc_base = accuracy_score(test_labels, y_pred_base)

improvement = f"{(f1_ft - f1_base) / f1_base * 100:.2f}%" if f1_base else "не определено"
comparison = (
    "=== Сравнение моделей ===\n"
    f"IMDb, {len(test_labels)} примеров из валидационной выборки дня 5.\n\n"
    f"=== Fine-tuned Model ===\n{report_ft}\n"
    f"  F1 (macro): {f1_ft:.4f}\n  Accuracy: {acc_ft:.4f}\n\n"
    f"=== Baseline Model ===\n{report_base}\n"
    f"  F1 (macro): {f1_base:.4f}\n  Accuracy: {acc_base:.4f}\n\n"
    f"Относительное улучшение F1: {improvement}\n"
    f"Изменение Accuracy: {(acc_ft - acc_base) * 100:+.2f} п.п.\n"
)
print(comparison)

# Задача 7. Сохранение результатов сравнения
(project_dir / "comparison_results.txt").write_text(comparison, encoding="utf-8")

# День 7. Анализ ошибок дообученной модели

# Задача 1. Сопоставляем прогнозы дня 6 с разметкой.
df_test = pd.DataFrame({
    "text": test_texts,
    "true_label": test_labels,
    "pred_label": y_pred_ft,
    "confidence": [p["confidence"] for p in preds_ft_all],
})
df_test["text_length"] = df_test["text"].str.len()
df_test["mistake"] = df_test["true_label"] != df_test["pred_label"]
errors = df_test[df_test["mistake"]]
fp = errors[(errors["pred_label"] == 1) & (errors["true_label"] == 0)]
fn = errors[(errors["pred_label"] == 0) & (errors["true_label"] == 1)]

# Задача 2. Сравниваем частоту ошибок с отрицаниями и без них.
has_negation = df_test["text"].str.contains(r"\b(?:not|never|no)\b|n['’]t\b", case=False)
analysis = [
    "=== АНАЛИЗ ОШИБОК ===",
    f"DistilBERT после дообучения · IMDb · валидация дня 5 · {len(df_test)} примеров",
    "0 — отрицательный отзыв, 1 — положительный.",
    f"Всего ошибок: {len(errors)}",
    f"False Positives: {len(fp)}",
    f"False Negatives: {len(fn)}",
    "",
    "=== НАБЛЮДЕНИЯ ===",
    f"Положительных прогнозов: {sum(y_pred_ft)}. Положительных по разметке: {sum(test_labels)}.",
    f"Средняя длина ошибочных текстов: {errors['text_length'].mean():.1f} символа.",
    f"Средняя длина всех текстов: {df_test['text_length'].mean():.1f} символа.",
    "Частота ошибок по наличию слов not, never, no и сокращений с n't:",
]
for name, group in [("С отрицанием", df_test[has_negation]), ("Без него", df_test[~has_negation])]:
    if len(group):
        count = group["mistake"].sum()
        analysis.append(f"  {name}: {count} из {len(group)} ({count / len(group):.1%}).")

analysis.append("Это наблюдение на одной выборке. По нему нельзя установить причину ошибки.")
analysis.append(f"Ошибок с уверенностью модели от 90%: {(errors['confidence'] >= 0.9).sum()}.")
print("\n".join(analysis))

# Примеры из нашей выборки. Добавляем комментарии, только если фраза попала в ошибки.
observations = {
    "Predictable, but not a bad watch.": "После but автор смягчает критику оборотом not a bad watch.",
    "You can find better movies at youtube.": "Слово better относится к другим фильмам. Сравнение критикует этот фильм.",
    "Glad I didn't pay to see it.": "Автор рад, что не заплатил за просмотр. Это косвенная критика фильма.",
    "A world better than 95% of the garbage in the theatres today.": "Слово garbage относится к другим фильмам. Сам фильм автор хвалит.",
}
for title, group in [("FALSE POSITIVES", fp), ("FALSE NEGATIVES", fn)]:
    print(f"\n=== {title} ===")
    for row in group.head(5).itertuples():
        print(f"{row.true_label} → {row.pred_label} | {row.text[:100]}")

    analysis.extend(["", f"=== {title} ({len(group)}) ==="])
    for row in group.itertuples():
        analysis.extend([
            "",
            f"Текст: {row.text}",
            f"Истинный класс: {row.true_label}, предсказан: {row.pred_label}, уверенность: {row.confidence:.2%}",
        ])
        if row.text in observations:
            analysis.append(observations[row.text])

(project_dir / "error_analysis.txt").write_text("\n".join(analysis) + "\n", encoding="utf-8")

# Показываем графики после сохранения результатов.
if plt.get_backend().lower() != "agg":
    plt.show()
