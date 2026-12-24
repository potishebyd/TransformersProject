# Анализ тональности киноотзывов с DistilBERT

Учебный проект за семь дней. Модель читает отзыв на английском и выбирает один из двух классов, отрицательный (`0`) или положительный (`1`). Демо показывает вероятности обоих классов. Длинные отзывы обрезаются до 128 токенов, включая служебные.

## Запуск демо

Веса модели в репозиторий не входят. После клонирования сначала запустите обучение по инструкции ниже. Если окружение `.venv` уже настроено и есть файл `fine_tuned_model/model.safetensors`, выполните из папки проекта

```bash
.venv/bin/python app.py
```

Откройте [локальное демо](http://127.0.0.1:7860), введите текст или выберите пример и нажмите **Определить тональность**. Чтобы остановить сервер, нажмите Ctrl+C в терминале.

Попробуйте `It was okay, nothing special.` Сохранённая модель даёт 51,51% за положительный класс и 48,49% за отрицательный. Она выбирает положительный класс с небольшим перевесом. Нейтрального класса у неё нет.

## Установка с нуля

Команды для macOS и Linux. Проект проверен на Python 3.15. Склонируйте репозиторий и установите зависимости.

```bash
git clone https://github.com/potishebyd/TransformersProject.git
cd TransformersProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install gradio==6.34.0 transformers==5.27.1 torch==2.15.0
python -m pip install numpy pandas scikit-learn matplotlib seaborn
```

Чтобы выполнить задания всех семи дней, получить веса при их отсутствии или обновить отчёты, в активированном окружении выполните

```bash
python main.py
```

При первом запуске `main.py` нужен интернет для загрузки `distilbert-base-uncased`. Скрипт заново обучает логистическую регрессию. Если файла `fine_tuned_model/model.safetensors` нет, он также дообучает DistilBERT три эпохи и сохраняет модель с токенизатором. При наличии весов этот этап пропускается. Для запуска без окон с графиками используйте `MPLBACKEND=Agg python main.py`.

После этого запустите `python app.py`. Демо загружает модель локально и доступно только на этом компьютере.

## Структура проекта

В [main.py](main.py) задания идут по порядку. В дни 1–3 мы разбираем токенизацию, эмбеддинги и внимание. В день 4 обучаем логистическую регрессию на векторах `[CLS]` замороженного DistilBERT. В день 5 дообучаем энкодер вместе с классификационной головой. В дни 6–7 сравниваем прогнозы и разбираем ошибки.

| Файл или папка | Содержимое |
|---|---|
| [imdb.csv](imdb.csv) | Английские отзывы и метки классов в колонках `text` и `label` |
| [attention/](attention/) | Карты внимания разных голов и слоёв |
| [baseline_results.txt](baseline_results.txt) | Метрики логистической регрессии |
| [fine_tuned_model/](fine_tuned_model/) | Конфигурация и токенизатор. Веса создаются локально при обучении |
| [fine_tuned_results.txt](fine_tuned_results.txt) | Метрики по эпохам |
| [comparison_results.txt](comparison_results.txt) | Сравнение моделей по классам |
| [confusion_matrix.png](confusion_matrix.png) | Матрицы ошибок обеих моделей |
| [confusion_matrix_finetuned.png](confusion_matrix_finetuned.png) | Матрица ошибок дообученного DistilBERT |
| [error_analysis.txt](error_analysis.txt) | Все ошибки, метки, вероятности выбранного класса и наблюдения |
| [app.py](app.py) | Локальное приложение Gradio |

## Данные и результаты

Источник данных — часть IMDb из [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), D. Kotzias, UCI, 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Данные приведены к формату CSV. После удаления повторов осталось 997 текстов. При разбиении сохранили пропорции классов и задали `random_state=42`. В обучение попали 797 отзывов, в валидацию — 200.

| Модель | Macro F1 | Accuracy | Верных ответов |
|---|---:|---:|---:|
| DistilBERT + логистическая регрессия | 0,8950 | 89,5% | 179 из 200 |
| Дообученный DistilBERT | 0,9046 | 90,5% | 181 из 200 |

После дообучения macro F1 выросла на 1,07% относительно исходного значения, а accuracy — на 1 процентный пункт. Для сравнения использовали те же 200 отзывов, по которым следили за обучением в день 5. Отдельной независимой тестовой выборки в проекте нет.

### Где модель ошибается

Дообученная модель приняла 16 отрицательных отзывов за положительные (False Positive) и 3 положительных за отрицательные (False Negative). Например, в отзыве *Glad I didn't pay to see it.* автор рад, что не заплатил за просмотр. Модель оценила вероятность положительного класса в 94,87%, хотя автор критикует фильм.

Среди отзывов с `not`, `never`, `no` или сокращениями с `n't` модель ошиблась в 9 случаях из 42 (21,4%). Среди остальных — в 10 из 158 (6,3%). Это повод проверить больше фраз с отрицанием. По этим данным нельзя установить причину конкретной ошибки.

## Прогноз из Python

Запустите пример из папки проекта с сохранённой моделью.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

path = "./fine_tuned_model"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path)
model.eval()

text = "This movie was absolutely fantastic!"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0]

pred = probs.argmax().item()
print(model.config.id2label[pred], f"{probs[pred].item():.2%}")
```

Вывод сохранённой модели — `positive 99.48%`.
