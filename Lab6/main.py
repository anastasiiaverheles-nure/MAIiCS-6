import sys
from pathlib import Path

import ollama

# Дві моделі для порівняння, наприклад ['gemma3:4b', 'llama3.2'].
# Якщо список порожній, програма сама візьме дві встановлені моделі.
MODELS = []

FOLDER = Path(__file__).parent
IMAGE = FOLDER / 'image.png'
OPTIONS = {'temperature': 0, 'seed': 42}  # щоб результати менше змінювалися між запусками

CHAT_QUESTIONS = [
    'Що таке фішинг? Поясни українською у 2-3 реченнях.',
    'Наведи один приклад такої атаки.',
]
GENERATE_PROMPT = 'Напиши українською короткий лист співробітникам (до 5 речень) про те, як розпізнати фішинг.'
IMAGE_PROMPT = 'Опиши українською, що зображено на картинці: фігури, кольори та текст.'


def get_capabilities(model):
    return ollama.show(model).capabilities or ['completion']


def choose_models():
    if MODELS:
        return MODELS
    installed = [m.model for m in ollama.list().models]
    # моделі для вкладень (embeddings) не вміють генерувати текст
    installed = [m for m in installed if 'completion' in get_capabilities(m)]
    # спочатку моделі, які розуміють зображення
    installed.sort(key=lambda m: 'vision' not in get_capabilities(m))
    return installed[:2]


def chat(model):
    """Чат-бот: модель бачить попередні повідомлення діалогу."""
    messages = []
    text = ''
    responses = []
    for question in CHAT_QUESTIONS:
        messages.append({'role': 'user', 'content': question})
        response = ollama.chat(model=model, messages=messages, options=OPTIONS)
        messages.append({'role': 'assistant', 'content': response.message.content})
        text += f'Користувач: {question}\nМодель: {response.message.content}\n\n'
        responses.append(response)
    return text, responses


def generate(model):
    """Генерація тексту за одним запитом."""
    response = ollama.generate(model=model, prompt=GENERATE_PROMPT, options=OPTIONS)
    return f'Запит: {GENERATE_PROMPT}\nМодель: {response.response}\n\n', [response]


def multimodal(model):
    """Мультимодальні дані: текст і зображення."""
    if 'vision' not in get_capabilities(model):
        return 'Ця модель не підтримує зображення.\n\n', []
    response = ollama.chat(
        model=model,
        messages=[{'role': 'user', 'content': IMAGE_PROMPT, 'images': [str(IMAGE)]}],
        options=OPTIONS,
    )
    return f'Запит: {IMAGE_PROMPT}\nМодель: {response.message.content}\n\n', [response]


def get_stats(responses):
    """Час, кількість токенів і швидкість (Ollama повертає час у наносекундах)."""
    if not responses:
        return 'не виконувалося'
    seconds = sum(r.total_duration or 0 for r in responses) / 1e9
    tokens = sum(r.eval_count or 0 for r in responses)
    eval_seconds = sum(r.eval_duration or 0 for r in responses) / 1e9
    speed = tokens / eval_seconds if eval_seconds else 0
    return f'{seconds:.1f} с, {tokens} токенів, {speed:.1f} токенів/с'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    models = choose_models()
    if not models:
        print('Немає встановлених моделей. Виконайте в терміналі: ollama pull gemma3:4b')
        return
    if len(models) < 2:
        print('Знайдено лише одну модель, а для лабораторної потрібно дві: ollama pull llama3.2')
    print('Моделі:', ', '.join(models))

    tasks = [('Чат-бот', chat), ('Генерація тексту', generate), ('Мультимодальні дані', multimodal)]
    comparison = 'Порівняння моделей\n\n'

    for model in models:
        result = f'Модель: {model}\n\n'
        comparison += f'{model}\n'
        for name, task in tasks:
            print(f'\n{model}: {name}...')
            text, responses = task(model)
            stats = get_stats(responses)
            print(text + stats)
            result += f'{name}\n\n{text}Статистика: {stats}\n\n'
            comparison += f'  {name}: {stats}\n'
        comparison += '\n'

        # символи : та / не можна використовувати в назві файлу
        file_name = 'result_' + model.replace(':', '_').replace('/', '_') + '.txt'
        (FOLDER / file_name).write_text(result, encoding='utf-8')
        print('Збережено:', file_name)

    (FOLDER / 'comparison.txt').write_text(comparison, encoding='utf-8')
    print('\n' + comparison + 'Збережено: comparison.txt')


if __name__ == '__main__':
    try:
        main()
    except ConnectionError:
        print('Немає зв\'язку з Ollama. Запустіть застосунок Ollama і спробуйте ще раз.')
    except ollama.ResponseError as error:
        print('Помилка Ollama:', error.error)
