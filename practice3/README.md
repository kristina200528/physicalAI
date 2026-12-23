# Практика 3. Визуальная политика Franka Panda

[Отчёт](results.md) содержит сводную таблицу на 50 эпизодов для каждой политики, график обучения и анализ причин неудачных захватов. В `logs/` находятся исходные журналы rollout, файлы TensorBoard, кадры демонстрации и видео. В `dataset/` сохранены два демонстрационных эпизода в формате NPZ.

## Воспроизведение

Код и сцена собраны в этой папке. Из `practice3/` можно собрать CPU-образ и выполнить тесты.

```powershell
docker build -f environment/Dockerfile.cpu -t physicalai-practice3-cpu .
docker run --rm --mount "type=bind,source=$($PWD.Path),target=/workspace" physicalai-practice3-cpu python3 -m pytest -q
```

Чекпоинты BC с состоянием оптимизатора весят около 136 МБ каждый. Они сохранены в Google Диске, в папке `Мой диск/physicalAI-practice3`. Для запуска rollout скачай `bc_1k/checkpoints/best.pt` и `bc_10k/checkpoints/best.pt` из этой папки в соответствующие папки под `practice3/logs/`. Архив датасетов курса хранится там же под именем `course-data.zip`. [Ноутбук Colab с журналом обучения](https://colab.research.google.com/drive/1fbpi1v72k1Tt33wDHTsICXFBEpZt-yTq)

Исходный проект и материалы предоставлены Яндекс Практикумом. [Урок со сводной таблицей](https://practicum.yandex.ru/learn/ap-physicalai-st/courses/82bb482c-6b1c-4e86-b35f-d863225509a9/sprints/1088776/topics/878ce19a-d248-4b0f-9f0b-a35373333826/lessons/aa197e85-499d-4b77-8e16-69cc9fe38224/)
