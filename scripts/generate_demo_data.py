"""Генерация демо-данных для трёх задач-профилей (эталон встроен в gt_*-колонки).

  data/input/calls.csv   — звонки оператор<->клиент (профиль default);
                           текст с метками '=== Диалог N ===' (regex-столбец dialogues_count).
  data/input/reviews.csv — отзывы о товарах (профиль reviews).
  data/input/tickets.csv — обращения в поддержку (профиль tickets).

Все сэмплируются из сценариев-шаблонов с известными метками (seed=42, воспроизводимо).
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SEED = 42
N_ROWS = 40
# CSV, а не xlsx: текст ячеек начинается с '=== Диалог N ===', а Excel принимает
# строку, начинающуюся с '=', за формулу и теряет её при чтении (превращает в NaN).
OUT = Path("data/input/calls.csv")

# Каждый сценарий: категория, тональность, доволен ли клиент, балл оператора, продукт, реплики.
SCENARIOS = [
    dict(category="доставка", tonality="негативная", satisfied=False, score=4, product="нет", turns=[
        "Клиент: Где мой заказ? Обещали привезти ещё вчера!",
        "Оператор: Здравствуйте, сейчас проверю статус... Вижу задержку на складе.",
        "Клиент: Это уже второй раз, очень неприятно.",
        "Оператор: Приношу извинения, поставлю пометку «срочно», привезут завтра до 12:00.",
        "Клиент: Ладно, жду.",
    ]),
    dict(category="доставка", tonality="нейтральная", satisfied=True, score=7, product="нет", turns=[
        "Клиент: Здравствуйте, хочу уточнить, где сейчас моя посылка.",
        "Оператор: Добрый день! По трек-номеру посылка в вашем городе, доставка завтра.",
        "Клиент: Хорошо, спасибо за информацию.",
        "Оператор: Пожалуйста, обращайтесь!",
    ]),
    dict(category="доставка", tonality="позитивная", satisfied=True, score=9, product="нет", turns=[
        "Клиент: Спасибо, курьер приехал раньше времени, очень удобно!",
        "Оператор: Рады слышать! Передам благодарность службе доставки.",
        "Клиент: Всё отлично, вы молодцы.",
    ]),
    dict(category="оплата", tonality="негативная", satisfied=False, score=3, product="нет", turns=[
        "Клиент: С меня дважды списали деньги за один заказ!",
        "Оператор: Здравствуйте, разберёмся. Назовите номер заказа.",
        "Клиент: 50431. Когда вернёте деньги?",
        "Оператор: Вижу двойное списание, оформил возврат, но он идёт до 10 дней.",
        "Клиент: Десять дней?! Это слишком долго.",
    ]),
    dict(category="оплата", tonality="позитивная", satisfied=True, score=9, product="подписка", turns=[
        "Клиент: Подскажите, как продлить подписку со скидкой?",
        "Оператор: Добрый день! Активирую промо-скидку 20% прямо сейчас.",
        "Клиент: Супер, спасибо большое!",
        "Оператор: Готово, подписка продлена. Хорошего дня!",
    ]),
    dict(category="оплата", tonality="нейтральная", satisfied=True, score=6, product="тариф", turns=[
        "Клиент: Хочу понять, за что списание 590 рублей.",
        "Оператор: Это ежемесячная плата за тариф «Стандарт».",
        "Клиент: А, понятно, тогда вопросов нет.",
    ]),
    dict(category="возврат", tonality="нейтральная", satisfied=True, score=6, product="нет", turns=[
        "Клиент: Хочу вернуть товар, не подошёл размер.",
        "Оператор: Без проблем, оформлю заявку на возврат. Деньги вернутся на карту.",
        "Клиент: Сколько ждать?",
        "Оператор: До 5 рабочих дней.",
        "Клиент: Хорошо, спасибо.",
    ]),
    dict(category="возврат", tonality="негативная", satisfied=False, score=4, product="нет", turns=[
        "Клиент: Я неделю назад оформил возврат, денег до сих пор нет!",
        "Оператор: Здравствуйте, проверяю... Заявка зависла в обработке.",
        "Клиент: Почему мне никто не сообщил?",
        "Оператор: Извините за неудобства, переотправляю на ускоренную обработку.",
    ]),
    dict(category="техподдержка", tonality="позитивная", satisfied=True, score=8, product="роутер", turns=[
        "Клиент: Не работает интернет после смены роутера.",
        "Оператор: Добрый день! Давайте проверим настройки. Введите в браузере 192.168.1.1.",
        "Клиент: Ввёл, открылась страница.",
        "Оператор: Отлично, сейчас вместе настроим. ...Готово, проверьте соединение.",
        "Клиент: Заработало! Спасибо, очень помогли.",
    ]),
    dict(category="техподдержка", tonality="негативная", satisfied=False, score=3, product="нет", turns=[
        "Клиент: Приложение постоянно вылетает, невозможно пользоваться!",
        "Оператор: Здравствуйте, какая версия приложения и модель телефона?",
        "Клиент: Не знаю я версий, просто сделайте чтобы работало.",
        "Оператор: Попробуйте переустановить приложение.",
        "Клиент: Уже пробовал, не помогает. Бесполезно.",
    ]),
    dict(category="техподдержка", tonality="нейтральная", satisfied=True, score=7, product="приложение", turns=[
        "Клиент: Как включить уведомления в приложении?",
        "Оператор: Зайдите в «Профиль» → «Настройки» → «Уведомления» и включите тумблер.",
        "Клиент: Нашёл, включил. Спасибо.",
    ]),
    dict(category="другое", tonality="нейтральная", satisfied=True, score=7, product="нет", turns=[
        "Клиент: Подскажите часы работы вашего офиса в центре.",
        "Оператор: Добрый день! Будни с 9:00 до 20:00, суббота до 18:00.",
        "Клиент: Понял, благодарю.",
    ]),
]


def build_text(scenarios) -> str:
    blocks = []
    for i, sc in enumerate(scenarios, 1):
        blocks.append(f"=== Диалог {i} ===\n" + "\n".join(sc["turns"]))
    return "\n\n".join(blocks)


def gen_calls():
    random.seed(SEED)
    rows = []
    for idx in range(1, N_ROWS + 1):
        primary = random.choice(SCENARIOS)
        k = random.choices([1, 2, 3], weights=[70, 22, 8])[0]
        chosen = [primary]
        if k > 1:
            same_cat = [s for s in SCENARIOS if s["category"] == primary["category"]]
            chosen += [random.choice(same_cat) for _ in range(k - 1)]
        rows.append({
            "id": f"CALL-{idx:04d}",
            "dialogue_text": build_text(chosen),
            "gt_tonality": primary["tonality"],
            "gt_client_satisfied": primary["satisfied"],
            "gt_quality_score": primary["score"],
            "gt_issue_category": primary["category"],
            "gt_product": primary["product"],
        })
    _save(rows, OUT, ["id", "gt_issue_category", "gt_tonality", "gt_quality_score"])


# ============================================================
#  Отзывы о товарах (профиль reviews)
# ============================================================

REVIEWS = [
    dict(sentiment="позитивный", recommends=True, rating=5, aspect="качество",
         text="Куртка отличного качества, тёплая, швы ровные. Ношу вторую неделю — доволен, советую."),
    dict(sentiment="негативный", recommends=False, rating=2, aspect="качество",
         text="Через неделю на ботинках треснула подошва. Качество совсем не соответствует цене, брать не стоит."),
    dict(sentiment="позитивный", recommends=True, rating=4, aspect="цена",
         text="За такие деньги — отличный набор посуды. Дешевле, чем в магазинах, а выглядит достойно."),
    dict(sentiment="негативный", recommends=False, rating=2, aspect="цена",
         text="Цена завышена вдвое. Обычный чехол, ничем не лучше дешёвых аналогов. Переплата."),
    dict(sentiment="позитивный", recommends=True, rating=5, aspect="доставка",
         text="Заказ приехал на день раньше срока, упаковка целая. Очень доволен скоростью доставки!"),
    dict(sentiment="негативный", recommends=False, rating=1, aspect="доставка",
         text="Ждал посылку три недели вместо пяти дней. Коробка помята. Ужасная логистика, не советую."),
    dict(sentiment="позитивный", recommends=True, rating=5, aspect="поддержка",
         text="Товар пришёл с браком, но поддержка мгновенно заменила без лишних вопросов. Спасибо за сервис!"),
    dict(sentiment="негативный", recommends=False, rating=2, aspect="поддержка",
         text="Пытался вернуть неисправный товар — поддержка неделю игнорирует, отписки. Отвратительно."),
    dict(sentiment="нейтральный", recommends=True, rating=3, aspect="качество",
         text="Наушники нормальные: звук средний, но за свои деньги ок. Ничего выдающегося, но пользоваться можно."),
    dict(sentiment="нейтральный", recommends=False, rating=3, aspect="другое",
         text="Товар как на картинке, работает. Но и восторга нет — обычная вещь, брать или нет решайте сами."),
    dict(sentiment="позитивный", recommends=True, rating=4, aspect="другое",
         text="В целом доволен покупкой, пользуюсь каждый день. Мелкие придирки есть, но рекомендую."),
    dict(sentiment="негативный", recommends=False, rating=1, aspect="качество",
         text="Полный брак: не включается из коробки. Потерянные деньги и время, категорически не советую."),
]


def gen_reviews():
    random.seed(SEED + 1)
    rows = []
    for idx in range(1, N_ROWS + 1):
        sc = random.choice(REVIEWS)
        rows.append({
            "id": f"REV-{idx:04d}",
            "review_text": sc["text"],
            "gt_sentiment": sc["sentiment"],
            "gt_recommends": sc["recommends"],
            "gt_rating": sc["rating"],
            "gt_aspect": sc["aspect"],
        })
    _save(rows, Path("data/input/reviews.csv"),
          ["id", "gt_sentiment", "gt_recommends", "gt_rating", "gt_aspect"])


# ============================================================
#  Обращения в поддержку (профиль tickets)
# ============================================================

TICKETS = [
    dict(category="баг", priority="высокий", needs_human=True,
         text="Приложение вылетает при оплате, деньги списались, а заказ не оформился!"),
    dict(category="баг", priority="средний", needs_human=True,
         text="После обновления кнопка «сохранить» не работает на странице профиля."),
    dict(category="вопрос", priority="низкий", needs_human=False,
         text="Здравствуйте, а есть ли тёмная тема в приложении?"),
    dict(category="вопрос", priority="низкий", needs_human=False,
         text="Подскажите, как сменить язык интерфейса на английский?"),
    dict(category="оплата", priority="высокий", needs_human=True,
         text="С меня дважды списали деньги за одну подписку. Верните лишнее!"),
    dict(category="оплата", priority="средний", needs_human=True,
         text="Оплатил заказ, но чек на почту так и не пришёл. Нужен для отчётности."),
    dict(category="аккаунт", priority="высокий", needs_human=True,
         text="Не могу войти третий день, письмо для сброса пароля не приходит. Там оплаченный аккаунт!"),
    dict(category="аккаунт", priority="средний", needs_human=True,
         text="Хочу полностью удалить свой аккаунт и все данные. Как это сделать?"),
    dict(category="предложение", priority="низкий", needs_human=False,
         text="Было бы здорово добавить экспорт отчётов в PDF."),
    dict(category="предложение", priority="низкий", needs_human=False,
         text="Предлагаю сделать виджет на главный экран телефона."),
    dict(category="баг", priority="высокий", needs_human=True,
         text="После обновления пропали все мои сохранённые данные! Это критично."),
    dict(category="вопрос", priority="средний", needs_human=False,
         text="Почему перестала работать синхронизация между устройствами после последнего апдейта?"),
]


def gen_tickets():
    random.seed(SEED + 2)
    rows = []
    for idx in range(1, N_ROWS + 1):
        sc = random.choice(TICKETS)
        rows.append({
            "id": f"TCK-{idx:04d}",
            "ticket_text": sc["text"],
            "gt_category": sc["category"],
            "gt_priority": sc["priority"],
            "gt_needs_human": sc["needs_human"],
        })
    _save(rows, Path("data/input/tickets.csv"),
          ["id", "gt_category", "gt_priority", "gt_needs_human"])


def _save(rows, out: Path, preview_cols):
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"OK: {len(df)} строк -> {out}")
    print(df[preview_cols].head(6).to_string(index=False))
    print()


def main():
    gen_calls()
    gen_reviews()
    gen_tickets()


if __name__ == "__main__":
    main()
