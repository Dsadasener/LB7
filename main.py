import csv
import re
import sys
import numpy as np
import matplotlib.pyplot as plt


def load_data_from_csv(filepath):
    try:
        with open(filepath, mode="r", encoding="utf-8-sig", newline="") as file:
            first_line = file.readline()
            if not first_line:
                raise ValueError("CSV-файл порожній.")
            file.seek(0)

            delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
            reader = csv.DictReader(file, delimiter=delimiter)

            if not reader.fieldnames:
                raise ValueError("Не вдалося прочитати заголовки CSV-файлу.")

            fields = [f.strip() for f in reader.fieldnames]
            lower_fields = {f.lower(): orig for f, orig in zip(fields, reader.fieldnames)}

            country_col = next(
                (orig for low, orig in lower_fields.items() if "country name" in low or low == "country"),
                None,
            )
            if country_col is None:
                raise KeyError("У файлі не знайдено колонку з назвами країн ('Country Name').")

            year_single_col = lower_fields.get("year")
            if year_single_col is not None:
                service_cols = {
                    "country name", "country", "country code", "year",
                    "series name", "series code", "indicator name", "indicator code",
                }
                value_col = next(
                    (orig for low, orig in lower_fields.items() if low not in service_cols),
                    None,
                )
                if value_col is None:
                    raise KeyError("У файлі не знайдено колонку зі значеннями показника.")

                indicator_name = value_col.strip()
                raw_records = {}
                all_years = set()

                for row in reader:
                    country = (row.get(country_col) or "").strip()
                    raw_year = (row.get(year_single_col) or "").strip()
                    raw_val = (row.get(value_col) or "").strip().replace(",", ".")
                    if not country or not raw_year:
                        continue
                    try:
                        year_int = int(raw_year)
                    except ValueError:
                        continue

                    if raw_val in ("", "..", "N/A", "null"):
                        val_float = np.nan
                    else:
                        try:
                            val_float = float(raw_val)
                        except ValueError:
                            val_float = np.nan

                    all_years.add(year_int)
                    raw_records.setdefault(country, {})[year_int] = val_float

                if not all_years:
                    raise ValueError("У файлі не знайдено жодного коректного року.")

                years = np.array(sorted(all_years), dtype=int)
                countries_data = {}
                for country, year_map in raw_records.items():
                    vals = np.array([year_map.get(y, np.nan) for y in years], dtype=float)
                    if not np.all(np.isnan(vals)):
                        countries_data[country] = vals

                if not countries_data:
                    raise ValueError("У файлі відсутні числові значення показника.")

                return years, countries_data, indicator_name

            indicator_col = next(
                (orig for low, orig in lower_fields.items() if "series name" in low or "indicator name" in low),
                None,
            )
            year_cols = []
            for field in reader.fieldnames:
                match = re.match(r"^(\d{4})", field.strip())
                if match:
                    year_cols.append((int(match.group(1)), field))

            if not year_cols:
                raise ValueError("У файлі не знайдено колонок із роками.")

            year_cols.sort(key=lambda item: item[0])
            years = np.array([y for y, _ in year_cols], dtype=int)
            countries_data = {}
            indicator_name = "Indicator value"

            for row in reader:
                country = (row.get(country_col) or "").strip()
                if not country:
                    continue
                if indicator_col and indicator_name == "Indicator value":
                    ind_val = (row.get(indicator_col) or "").strip()
                    if ind_val:
                        indicator_name = ind_val

                values = []
                for _, col_name in year_cols:
                    raw_val = (row.get(col_name) or "").strip().replace(",", ".")
                    if raw_val in ("", "..", "N/A", "null"):
                        values.append(np.nan)
                    else:
                        try:
                            values.append(float(raw_val))
                        except ValueError:
                            values.append(np.nan)

                arr = np.array(values, dtype=float)
                if not np.all(np.isnan(arr)):
                    countries_data[country] = arr

            if not countries_data:
                raise ValueError("У файлі не знайдено коректних числових даних.")

            return years, countries_data, indicator_name

    except FileNotFoundError:
        print(f"Помилка: файл '{filepath}' не знайдено. Перевірте шлях та назву файлу.")
    except PermissionError:
        print(f"Помилка: немає прав доступу для читання файлу '{filepath}'.")
    except UnicodeDecodeError:
        print("Помилка кодування: збережіть CSV-файл у кодуванні UTF-8.")
    except (csv.Error, KeyError, ValueError) as err:
        print(f"Помилка структури або даних у CSV-файлі: {err}")
    except Exception as err:
        print(f"Непередбачена помилка під час роботи з файлом: {err}")

    return None, None, None


def plot_line_chart(years, vals1, vals2, country1, country2, indicator_name):
    plt.figure(figsize=(9, 5))
    plt.plot(years, vals1, label=country1, marker="o", linewidth=2)
    plt.plot(years, vals2, label=country2, marker="s", linewidth=2)

    plt.title(f"Indicator dynamics for {country1} and {country2}", fontsize=14)
    plt.xlabel("Year", fontsize=12)
    plt.ylabel(indicator_name, fontsize=11)
    plt.xticks(years, rotation=45 if len(years) > 10 else 0)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_bar_chart_for_country(years, countries_data, indicator_name):
    available = sorted(countries_data.keys())
    lower_map = {name.lower(): name for name in available}

    print(f"\nЗавантажено країн: {len(available)}")
    preview = ", ".join(available[:10]) + (" ..." if len(available) > 10 else "")
    print("Приклад доступних країн:", preview)

    while True:
        user_input = input("Введіть назву країни для побудови стовпчастої діаграми: ").strip()
        if user_input.lower() in lower_map:
            selected_country = lower_map[user_input.lower()]
            break
        print(f"Країну '{user_input}' не знайдено у завантажених даних. Спробуйте ще раз.")

    values = countries_data[selected_country]
    x = np.arange(len(years))

    plt.figure(figsize=(9, 5))
    plt.bar(x, values, width=0.55, color="#1f77b4")

    plt.title(f"{indicator_name}: {selected_country}", fontsize=14)
    plt.xlabel("Year", fontsize=12)
    plt.ylabel(indicator_name, fontsize=11)
    plt.xticks(x, years, rotation=45 if len(years) > 10 else 0)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()


def plot_pie_chart_for_year(years, vals1, vals2, country1, country2, indicator_name):
    print(f"\nДоступні роки для порівняння: {', '.join(map(str, years))}")

    while True:
        raw_year = input("Введіть рік для побудови кругової діаграми: ").strip()
        try:
            selected_year = int(raw_year)
        except ValueError:
            print("Помилка: рік має бути цілим числом. Спробуйте ще раз.")
            continue

        matches = np.where(years == selected_year)[0]
        if len(matches) == 0:
            print(f"Даних за {selected_year} рік немає у файлі. Спробуйте інший рік.")
            continue

        idx = matches[0]
        v1, v2 = vals1[idx], vals2[idx]

        if np.isnan(v1) or np.isnan(v2):
            print(f"За {selected_year} рік відсутні дані для однієї з країн. Оберіть інший рік.")
            continue
        if v1 < 0 or v2 < 0 or (v1 + v2) == 0:
            print(f"За {selected_year} рік є від'ємні або нульові значення — кругову діаграму побудувати неможливо.")
            continue

        break

    data = np.array([v1, v2])
    labels = np.array([country1, country2])

    def func(pct, allvals):
        absolute = np.round(pct / 100.0 * np.sum(allvals), 2)
        return f"{pct:.1f}%\n({absolute})"

    plt.figure(figsize=(7, 6))
    wedges, texts, autotexts = plt.pie(
        data,
        labels=labels,
        autopct=lambda pct: func(pct, data),
        startangle=90,
    )

    plt.title(f"{indicator_name}\nComparison for {country1} and {country2} ({selected_year})", fontsize=13)
    plt.setp(autotexts, size=10, weight="bold")
    plt.tight_layout()
    plt.show()


def main():
    csv_filename = "gdp_per_capita_2015_2023.csv"

    years, countries_data, indicator_name = load_data_from_csv(csv_filename)
    if years is None:
        sys.exit(1)

    if len(years) < 2:
        print(f"Попередження: у файлі знайдено лише 1 рік ({years[0]}). Для графіків динаміки потрібні дані за кілька років.")

    country1 = "Ukraine"
    country2 = "United States"

    if country1 not in countries_data:
        print(f"Помилка: у CSV-файлі відсутні дані для '{country1}'.")
        sys.exit(1)

    if country2 not in countries_data:
        other_countries = [c for c in countries_data if c != country1]
        if not other_countries:
            print("Помилка: у CSV-файлі має бути ще хоча б одна країна окрім Ukraine.")
            sys.exit(1)
        country2 = other_countries[0]

    vals1 = countries_data[country1]
    vals2 = countries_data[country2]

    plot_line_chart(years, vals1, vals2, country1, country2, indicator_name)

    plot_bar_chart_for_country(years, countries_data, indicator_name)

    plot_pie_chart_for_year(years, vals1, vals2, country1, country2, indicator_name)


if __name__ == "__main__":
    main()