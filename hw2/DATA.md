# Данные Дзена

Кабанов Виталий Дмитриевич

Использован выданный отдельно `zen_dataset.tar.gz`. [Ссылка на архив из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0) при проверке не отдавала архив. Для воспроизведения нужна локальная копия.

SHA-256 файла — `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`.

## Запуск

Выполните из корня репозитория в терминале с Python 3.13. Путь к архиву можно заменить.

```bash
cd hw2
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
tar -xzf ~/Downloads/zen_dataset.tar.gz -C data zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
python -m jupyter lab experiments.ipynb
```

Выберите ядро созданного окружения и выполните все ячейки сверху вниз. Вложенные файлы `.gz` распаковывать не нужно. Для запуска из терминала вместо JupyterLab можно использовать команду ниже.

```bash
python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=1800 experiments.ipynb
```

Источники — `data/zen_dataset/user_ratings.gz` и `data/zen_dataset/item_meta.gz`. Популярность считается по выделенной истории. Готовые счётчики из `item_counts.csv` не используются. Данные и веса в репозитории отсутствуют.
