//! Интерфейс на egui: управление, статистика, параметры мира и окно нервной системы.

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke};
use sim::genome::{MEMORY, MORPHO};
use sim::{wrap_delta, CellRef, CellType, NUM_TYPES};

use crate::brain::{BrainRecorder, COLS};
use crate::palette::{activity_rgb8, type_rgb8, ColorMode};
use crate::render::ViewSettings;
use crate::runner::{SimState, AUTO_SAVE, QUICK_SAVE};

#[derive(Resource)]
pub struct UiState {
    pub show_stats: bool,
    pub show_params: bool,
    pub show_help: bool,
    pub circle_layout: bool,
    pub seed: u64,
    pub keep_laws: bool,
    raster: Option<egui::TextureHandle>,
    raster_version: u64,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            show_stats: true,
            show_params: false,
            show_help: false,
            circle_layout: false,
            seed: 42,
            keep_laws: false,
            raster: None,
            raster_version: u64::MAX,
        }
    }
}

fn c32(rgb: [u8; 3]) -> Color32 {
    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

fn type_color(t: CellType) -> Color32 {
    c32(type_rgb8(t))
}

pub fn ui_system(
    mut contexts: EguiContexts,
    mut sim: ResMut<SimState>,
    mut st: ResMut<UiState>,
    mut view: ResMut<ViewSettings>,
    rec: Res<BrainRecorder>,
    time: Res<Time>,
) -> Result {
    let ctx = contexts.ctx_mut()?.clone();
    control_window(&ctx, &mut sim, &mut st, &mut view);
    if st.show_stats {
        stats_window(&ctx, &sim, &mut st);
    }
    if st.show_params {
        params_window(&ctx, &mut sim, &mut st);
    }
    if st.show_help {
        help_window(&ctx, &mut st);
    }
    brain_window(&ctx, &mut sim, &mut st, &rec, time.elapsed_secs());
    if let Some((msg, t)) = &sim.message {
        if t.elapsed().as_secs_f32() < 3.0 {
            egui::Area::new(egui::Id::new("toast")).anchor(Align2::CENTER_BOTTOM, [0.0, -24.0]).show(&ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| ui.label(msg.as_str()));
            });
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ управление

fn control_window(ctx: &egui::Context, sim: &mut SimState, st: &mut UiState, view: &mut ViewSettings) {
    egui::Window::new("NeuroGame").default_pos([12.0, 12.0]).default_width(280.0).show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui.button(if sim.paused { "▶ Пуск" } else { "⏸ Пауза" }).clicked() {
                sim.paused = !sim.paused;
            }
            if ui.button("+1 тик").clicked() {
                sim.world.step();
                sim.refresh_selection();
            }
            ui.checkbox(&mut sim.turbo, "Турбо");
        });
        ui.add_enabled(
            !sim.turbo,
            egui::Slider::new(&mut sim.ticks_per_frame, 1..=200).logarithmic(true).text("тиков/кадр"),
        );
        let s = sim.world.stats.samples.last().cloned().unwrap_or_default();
        let day = sim::field::day_factor(&sim.world.params, sim.world.tick);
        ui.label(format!("Тик {}  ·  {:.0} тиков/с  ·  свет {:.0}%", sim.world.tick, sim.tps, day * 100.0));
        ui.label(format!(
            "Клеток {}  ·  организмов {}  ·  многоклеточных {}",
            sim.world.alive_count, s.organisms, s.multicell
        ));
        ui.label(format!(
            "Крупнейший: {} кл.  ·  поколение макс. {} / ср. {:.1}",
            s.max_size, s.max_generation, s.mean_generation
        ));
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("💾 Сохранить").clicked() {
                sim.save(QUICK_SAVE);
            }
            if ui.button("📂 Загрузить").clicked() {
                sim.load(QUICK_SAVE);
            }
            if ui.button("Автосейв").on_hover_text(AUTO_SAVE).clicked() {
                sim.load(AUTO_SAVE);
            }
        });
        ui.horizontal(|ui| {
            if let Some(seed) = sim.created_seed.take() {
                st.seed = seed;
            }
            if ui.button("🌱 Новый мир").on_hover_text("Каждый раз со случайным seed").clicked() {
                sim.new_world(sim::rng::random_seed(), st.keep_laws);
            }
            ui.label("seed");
            ui.add(egui::DragValue::new(&mut st.seed));
            if ui.button("Повторить").on_hover_text("Начать заново мир с этим seed").clicked() {
                sim.new_world(st.seed, true);
            }
        });
        ui.checkbox(&mut st.keep_laws, "новый мир — с законами этого")
            .on_hover_text("Без галочки новый мир получает законы и размер карты по умолчанию.");
        ui.separator();
        egui::ComboBox::from_label("Окраска").selected_text(view.color_mode.name()).show_ui(ui, |ui| {
            for m in ColorMode::ALL {
                ui.selectable_value(&mut view.color_mode, m, m.name());
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut view.show_bonds, "Связи");
            ui.checkbox(&mut view.show_field, "Пища");
            ui.checkbox(&mut view.show_light, "Свет");
            ui.checkbox(&mut view.show_nervous, "Синапсы");
        });
        ui.horizontal_wrapped(|ui| {
            ui.toggle_value(&mut st.show_stats, "📈 Статистика");
            ui.toggle_value(&mut st.show_params, "⚙ Параметры");
            ui.toggle_value(&mut st.show_help, "❓ Управление");
        });
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("🔍 Крупнейший (G)").clicked() {
                sim.select_largest();
            }
            if ui.button("⚡ Самый «нервный» (N)").clicked() {
                sim.select_most_neural();
            }
        });
        if sim.selected.is_some() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut sim.follow, "Следить (F)");
                if ui.button("Снять выбор (Esc)").clicked() {
                    sim.selected = None;
                    sim.follow = false;
                }
            });
        } else {
            ui.label(egui::RichText::new("Кликни по клетке — откроется её нервная система").italics());
        }
        egui::CollapsingHeader::new("Профиль, мс/тик").default_open(false).show(ui, |ui| {
            for (n, v) in sim::world::PASS_NAMES.iter().zip(sim.world.timings.ms.iter()) {
                ui.label(format!("{n:<12} {v:.2}"));
            }
        });
    });
}

fn help_window(ctx: &egui::Context, st: &mut UiState) {
    let mut open = st.show_help;
    egui::Window::new("Управление").open(&mut open).default_width(360.0).show(ctx, |ui| {
        ui.label("Колесо — зум к курсору · ПКМ/СКМ или WASD — панорама");
        ui.label("ЛКМ по клетке — выбрать организм; ЛКМ по клетке выбранного — инспектор клетки");
        ui.label("Пробел — пауза · . — шаг на паузе · F — следить · Esc — снять выбор");
        ui.label("G — крупнейший организм · N — организм с самой развитой нервной системой");
        ui.separator();
        ui.label("Цвета типов:");
        for t in CellType::ALL {
            ui.colored_label(type_color(t), format!("• {}", t.name()));
        }
        ui.separator();
        ui.label("Синапсы: оранжевые — возбуждающие, синие — тормозящие, зелёные — только что выросли.");
        ui.label("Бегущие точки — импульс от активной пресинаптической клетки.");
    });
    st.show_help = open;
}

// ------------------------------------------------------------------ статистика

fn chart(
    ui: &mut egui::Ui,
    title: &str,
    series: &[(&str, Color32, Vec<f32>)],
    joint: bool,
    height: f32,
) -> egui::Response {
    let width = ui.available_width().max(100.0);
    let (resp, painter) = ui.allocate_painter(vec2(width, height), Sense::hover());
    let out = resp.clone();
    let r = resp.rect;
    painter.rect_filled(r, 3.0, Color32::from_rgb(12, 14, 20));
    let joint_max = series.iter().flat_map(|s| s.2.iter()).fold(1e-6f32, |a, &b| a.max(b));
    for (_, color, data) in series {
        if data.len() < 2 {
            continue;
        }
        let maxv = if joint { joint_max } else { data.iter().fold(1e-6f32, |a, &b| a.max(b)) };
        let n = data.len();
        let pts: Vec<Pos2> = data
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                pos2(r.left() + i as f32 / (n - 1) as f32 * r.width(), r.bottom() - 3.0 - v / maxv * (r.height() - 18.0))
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.3, *color)));
    }
    let title_rect =
        painter.text(r.left_top() + vec2(5.0, 2.0), Align2::LEFT_TOP, title, FontId::proportional(11.0), Color32::GRAY);
    let fmt = |name: &str, last: f32| {
        if last.fract().abs() > 1e-3 && last < 100.0 { format!("{name} {last:.2}") } else { format!("{name} {last:.0}") }
    };
    let last = |data: &[f32]| data.last().copied().unwrap_or(0.0);
    let legend: Vec<_> = series
        .iter()
        .map(|(name, color, data)| {
            (painter.layout_no_wrap(fmt(name, last(data)), FontId::proportional(11.0), *color), *color)
        })
        .collect();
    let legend_width: f32 = legend.iter().map(|(g, _)| g.size().x + 8.0).sum();
    if series.len() > 3 || title_rect.right() + legend_width + 5.0 > r.right() {
        // Легенда не помещается рядом с заголовком — под графиком.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            for (name, color, data) in series {
                ui.label(egui::RichText::new(fmt(name, last(data))).small().color(*color));
            }
        });
        return out;
    }
    let mut x = r.right() - 5.0;
    for (galley, color) in legend.into_iter().rev() {
        x -= galley.size().x;
        painter.galley(pos2(x, r.top() + 2.0), galley, color);
        x -= 8.0;
    }
    out
}

fn stats_window(ctx: &egui::Context, sim: &SimState, st: &mut UiState) {
    let mut open = st.show_stats;
    let screen = ctx.content_rect();
    egui::Window::new("📈 Эволюция")
        .open(&mut open)
        // В автопроверке окно раскрыто, чтобы графики попадали на скриншот.
        .default_open(std::env::var_os("NG_AUTOTEST").is_some())
        .default_pos([12.0, screen.bottom() - 40.0]).default_width(380.0).show(ctx, |ui| {
        let ss = &sim.world.stats.samples;
        let col = |f: &dyn Fn(&sim::stats::Sample) -> f32| ss.iter().map(f).collect::<Vec<f32>>();
        chart(
            ui,
            "Население",
            &[
                ("клетки", Color32::from_rgb(220, 220, 230), col(&|s| s.cells as f32)),
                ("организмы", Color32::from_rgb(120, 150, 220), col(&|s| s.organisms as f32)),
            ],
            false,
            70.0,
        );
        chart(
            ui,
            "Многоклеточность",
            &[
                ("многокл.", Color32::from_rgb(255, 160, 70), col(&|s| s.multicell as f32)),
                ("макс. размер", Color32::from_rgb(200, 110, 255), col(&|s| s.max_size as f32)),
                ("ср. размер", Color32::from_rgb(120, 230, 200), col(&|s| s.mean_multi_size)),
            ],
            false,
            70.0,
        );
        let types: Vec<(&str, Color32, Vec<f32>)> = CellType::ALL
            .iter()
            .map(|&t| (t.name(), type_color(t), col(&|s| s.types[t as usize] as f32)))
            .collect();
        chart(ui, "Типы клеток", &types, true, 90.0);
        chart(
            ui,
            "Нервная система",
            &[
                ("синапсы", Color32::from_rgb(255, 190, 90), col(&|s| s.synapses as f32)),
                ("доля нейро-клеток", Color32::from_rgb(200, 110, 255), col(&|s| s.neural_fraction)),
            ],
            false,
            70.0,
        )
        .on_hover_text("Нейро-клетки — нейроны, сенсоры и моторы; доля считается среди клеток многоклеточных.");
        chart(
            ui,
            "Мозг: организмы с дугой сенсор → мотор/рот",
            &[
                ("любая дуга", Color32::from_rgb(120, 200, 255), col(&|s| s.arc_orgs as f32)),
                ("через нейрон", Color32::from_rgb(255, 120, 200), col(&|s| s.arc_neuron_orgs as f32)),
                ("нейронов у лучшего", Color32::from_rgb(255, 230, 120), col(&|s| s.arc_max_neurons as f32)),
            ],
            false,
            70.0,
        )
        .on_hover_text(
            "Дуга — путь по синапсам (|w| ≥ 0.1) внутри организма от сенсора до мотора или рта.\n\
             «Через нейрон» — путь проходит хотя бы через один интернейрон: это и есть зачаток мозга.",
        );
        chart(
            ui,
            "Поколения",
            &[
                ("макс.", Color32::from_rgb(255, 120, 120), col(&|s| s.max_generation as f32)),
                ("сред.", Color32::from_rgb(255, 210, 160), col(&|s| s.mean_generation)),
            ],
            true,
            60.0,
        );
        let s = &sim.world.stats;
        ui.label(format!(
            "Рождений {} · смертей {} · спор {} · распадов {} · синапсов выросло {} / обрезано {}",
            s.births, s.deaths, s.spores, s.fragments, s.syn_grown, s.syn_pruned
        ));
    });
    st.show_stats = open;
}

fn params_window(ctx: &egui::Context, sim: &mut SimState, st: &mut UiState) {
    let mut open = st.show_params;
    egui::Window::new("⚙ Законы мира").open(&mut open).default_width(320.0).show(ctx, |ui| {
        let p = &mut sim.world.params;
        ui.label(egui::RichText::new("Меняются на лету. Сохраняются вместе с миром.").small());
        ui.add(egui::Slider::new(&mut p.max_cells, 1000..=200_000).logarithmic(true).text("лимит клеток"));
        ui.add(egui::Slider::new(&mut p.min_cells, 0..=2000).text("самозарождение до"));
        ui.separator();
        ui.add(egui::Slider::new(&mut p.light_gain, 0.0..=0.2).text("сила фотосинтеза"))
            .on_hover_text("Много света — фотосинтетики забивают мир вплотную, и двигаться становится незачем.");
        ui.add(egui::Slider::new(&mut p.light_cap_per_cell, 0.5..=6.0).text("свет на ячейку"));
        ui.add(egui::Slider::new(&mut p.shading, 1.0..=5.0).text("затенение в толпе"))
            .on_hover_text("Насколько фотосинтетики в толпе заслоняют друг другу свет.\n1 — делят его поровну и сбиваются вплотную; больше — толпа редеет, и появляется место плавать.");
        ui.add(egui::Slider::new(&mut p.night_light, 0.0..=1.0).text("свет ночью"));
        ui.add(egui::Slider::new(&mut p.day_length, 500.0..=30_000.0).logarithmic(true).text("длина суток"));
        ui.add(egui::Slider::new(&mut p.spot_speed, 0.0..=10.0).text("дрейф солнечных пятен"));
        ui.add(egui::Slider::new(&mut p.nutrient_regen, 0.0..=0.005).text("прирост пищи"));
        ui.add(egui::Slider::new(&mut p.vents, 0..=100).text("жерла (источники пищи)"))
            .on_hover_text("Источники пищи: живут ограниченное время, потом появляются в другом месте.\nЕду глаза чуют издалека.");
        ui.add(egui::Slider::new(&mut p.vent_rate, 0.0..=10.0).text("мощность жерла"));
        ui.add(egui::Slider::new(&mut p.chunk_food, 0.0..=150.0).text("куски еды из жерл"))
            .on_hover_text("Жерло выбрасывает куски такого размера в разные стороны. Отгрызать от куска может только рот, который его касается.\n0 — прежний закон: еда сочится ровным пятном вокруг жерла.");
        ui.add(egui::Slider::new(&mut p.chunk_throw, 0.0..=600.0).text("дальность выброса"));
        ui.add(egui::Slider::new(&mut p.chunk_bite, 0.01..=0.5).logarithmic(true).text("рот отгрызает за тик"));
        ui.add(egui::Slider::new(&mut p.chunk_melt, 0.0..=0.02).logarithmic(true).text("куски крошатся"))
            .on_hover_text("Какая доля куска за тик превращается в крошки. Крошки ест кто угодно, не только рот.");
        ui.add(egui::Slider::new(&mut p.vent_spread, 0.0..=400.0).text("разброс пищи у жерла"))
            .on_hover_text("Только без кусков еды. Радиус круга, по которому жерло рассыпает пищу.\n0 — вся еда в одной точке, и вокруг неё давка.");
        ui.add(egui::Slider::new(&mut p.eat_crowding, 0.0..=5.0).text("теснота у еды"))
            .on_hover_text("Насколько труднее есть в толпе: несъеденная пища расплывается вокруг.");
        ui.add(egui::Slider::new(&mut p.vent_life, 300..=60_000).logarithmic(true).text("жизнь жерла, тиков"));
        ui.add(egui::Slider::new(&mut p.scent_range, 0.0..=1000.0).text("дальность запаха еды"))
            .on_hover_text("Сенсор чует, с какой стороны несъеденная еда, даже издалека. 0 — чует только вплотную.");
        ui.add(egui::Slider::new(&mut p.vent_speed, 0.0..=1.0).text("скорость жерл"))
            .on_hover_text("Насколько быстро источники пищи плывут по миру (px за тик, у каждого немного своя).\n0 — стоят на месте.");
        ui.add(egui::Slider::new(&mut p.nutrient_decay, 0.0..=0.005).logarithmic(true).text("распад пищи"));
        ui.add(egui::Slider::new(&mut p.tissue_saving, 0.0..=0.9).text("экономия ткани"))
            .on_hover_text("Насколько дешевле базовый метаболизм клетки, окружённой соседями по организму.");
        ui.add(egui::Slider::new(&mut p.detach_cost, 0.0..=1.5).text("цена отрыва клетки"))
            .on_hover_text("Сколько энергии теряет клетка, отрываясь от организма. 0 — рассыпаться можно бесплатно.");
        ui.add(egui::Slider::new(&mut p.detach_chance, 0.005..=1.0).logarithmic(true).text("лёгкость отрыва"))
            .on_hover_text("1 — клетка отрывается, как только захотела; меньше — должна хотеть этого долго.");
        ui.add(egui::Slider::new(&mut p.retype_cost, 0.0..=2.0).text("цена смены профессии"))
            .on_hover_text("Сколько энергии теряет клетка, меняя тип. Стволовая специализируется бесплатно.\n0 — молодые клетки мечутся между типами, и мотор то и дело превращается в рот.");
        ui.add(egui::Slider::new(&mut p.body_plan, 0..=100).text("чертёж тела, клеток до"))
            .on_hover_text("Тело растёт по чертежу из генома: у детей такое же тело, раны зарастают, потомство даёт только взрослый.\nЗдесь — самый большой разрешённый чертёж. 0 — прежний закон: каждая клетка решает сама.");
        ui.add(egui::Slider::new(&mut p.plan_mutation, 0.0..=1.0).text("мутации чертежа"))
            .on_hover_text("Как часто у потомка меняется одна деталь тела: клетка добавилась, исчезла или сменила тип.");
        ui.add(egui::Slider::new(&mut p.birth_share, 0.1..=1.0).text("размер детёныша"))
            .on_hover_text("С какой доли взрослого тела начинается жизнь. Крошечная спора большим телом не вырастает.");
        ui.add(egui::Slider::new(&mut p.kin_tolerance, 0.0..=1.0).text("терпимость к своим"))
            .on_hover_text("1 — клетки одного тела не теснят друг друга у еды и на свету, 0 — мешают, как чужие.");
        ui.add(egui::Slider::new(&mut p.spore_size, 1..=12).text("клеток в споре, до"))
            .on_hover_text("Только без чертежа тела. Спора уносит с собой копии соседних клеток с их типами, например сенсор вместе с мотором.\nТочный размер решает геном. 1 — всегда одна клетка, тело собирается с нуля.");
        ui.separator();
        ui.add(egui::Slider::new(&mut p.syn_budget, 0.5..=20.0).logarithmic(true).text("предел силы входов"))
            .on_hover_text("Наибольшая сумма весов входящих синапсов клетки. Больше — нейроны легче залипают на максимуме.");
        ui.add(egui::Slider::new(&mut p.fatigue, 0.0..=6.0).text("усталость нейронов"))
            .on_hover_text("Насколько слабеет нейрон, который долго возбуждён.");
        ui.add(egui::Slider::new(&mut p.motor_fatigue, 0.0..=6.0).text("усталость моторов"))
            .on_hover_text("Насколько слабеет мотор, который долго включён без перемен. 0 — может толкать вечно.");
        ui.separator();
        ui.add(egui::Slider::new(&mut p.bite, 0.0..=1.0).text("сила укуса"));
        ui.add(egui::Slider::new(&mut p.bite_cost, 0.0..=0.02).text("цена укуса"))
            .on_hover_text("Сколько энергии за тик тратит раскрытый рот, даже если кусать некого.");
        ui.add(egui::Slider::new(&mut p.armor_protection, 0.0..=1.0).text("защита брони"));
        ui.add(egui::Slider::new(&mut p.armor_shield, 0.0..=1.0).text("броня прикрывает соседей"))
            .on_hover_text("Какую долю своей защиты каждая клетка брони даёт соседям, с которыми связана.");
        ui.add(egui::Slider::new(&mut p.armor_skin, 0.0..=1.0).text("броня только снаружи"))
            .on_hover_text("1 — плита прикрывает соседа лишь с той стороны, где стоит, и внутрь тела не прячется.\n0 — прежний закон: защищает всех соседей сразу, даже из середины тела.");
        ui.add(egui::Slider::new(&mut p.size_protection, 0.0..=4.0).text("защита размером"))
            .on_hover_text("Чем крупнее организм, тем слабее укус по его клеткам: укус / (1 + k·ln(размер)).\nОдиночки — лёгкая добыча.");
        ui.add(egui::Slider::new(&mut p.size_advantage, 0.0..=2.0).text("гонка размеров"))
            .on_hover_text("Насколько крупный кусает мелкого сильнее, чем мелкий крупного. 0 — размер хищника не важен.");
        ui.add(egui::Slider::new(&mut p.size_saving, 0.0..=0.6).text("экономия крупного тела"))
            .on_hover_text("Насколько меньше энергии тратит клетка в большом теле. В природе около 0.25.");
        ui.add(egui::Slider::new(&mut p.wall_density, 0.0..=20.0).text("стены"))
            .on_hover_text("Сколько каменных гряд на участке 1000×1000. Стены ставятся заново, как только сдвинешь.");
        ui.add(egui::Slider::new(&mut p.wall_length, 50.0..=1000.0).text("длина стен"));
        ui.add(egui::Slider::new(&mut p.wall_sight, 0.0..=300.0).text("видимость стен"))
            .on_hover_text("С какого расстояния глаз замечает стену перед собой.");
        ui.add(egui::Slider::new(&mut p.brain_wires, 0..=300).text("врождённый мозг, связей до"))
            .on_hover_text("Дети наследуют точную схему мозга: чутьё каждого глаза и вес каждой связи.\n0 — прежний закон: веса общие на пару типов клеток.");
        ui.add(egui::Slider::new(&mut p.brain_mutation, 0.0..=1.0).text("мутации мозга"))
            .on_hover_text("Как часто у детёныша меняется мозг.");
        ui.add(egui::Slider::new(&mut p.motor_force, 0.0..=10.0).text("сила моторов"));
        ui.add(egui::Slider::new(&mut p.body_thrust, 0.0..=1.0).text("тяга на всё тело"))
            .on_hover_text("мотор толкает и поворачивает тело целиком: два мотора — уже руль; 0 — толкает только свою клетку");
        ui.add(egui::Slider::new(&mut p.streamline, 0.0..=1.0).text("обтекаемость"))
            .on_hover_text("Насколько легче крупному телу скользить в воде. 0 — чем больше тело, тем оно медленнее.");
        ui.add(egui::Slider::new(&mut p.motor_wobble, 0.0..=3.0).text("рыскание"))
            .on_hover_text("Насколько случайно мотор меняет курс при слабом сигнале. На сильном он всегда толкает прямо.");
        ui.add(egui::Slider::new(&mut p.motor_act_cost, 0.0..=0.02).text("цена движения"))
            .on_hover_text("Сколько энергии за тик тратит мотор, работающий в полную силу.");
        ui.add(egui::Slider::new(&mut p.share_rate, 0.0..=0.3).text("обмен энергией"));
        ui.add(egui::Slider::new(&mut p.blood_flow, 0.0..=1.0).text("кровоток"))
            .on_hover_text("Насколько общая сытость у всего тела. 0 — голодное тело первыми теряет мотор и глаз.");
        ui.add(egui::Slider::new(&mut p.synapse_cost, 0.0..=0.003).text("цена синапса"));
        ui.add(egui::Slider::new(&mut p.base_cost, 0.0..=0.02).text("базовый метаболизм"));
        ui.add(egui::Slider::new(&mut p.divide_energy, 0.5..=3.0).text("энергия деления"));
        ui.add(egui::Slider::new(&mut p.max_age, 300..=20_000).logarithmic(true).text("макс. возраст клетки"));
        if ui.button("Сбросить к умолчанию").clicked() {
            let ws = p.world_size;
            *p = sim::Params { world_size: ws, ..Default::default() };
        }
    });
    st.show_params = open;
}

// ------------------------------------------------------------------ нервная система

fn type_rank(k: CellType) -> u8 {
    match k {
        CellType::Sensor => 0,
        CellType::Neuron => 1,
        CellType::Motor => 2,
        CellType::Mouth => 3,
        CellType::Photo => 4,
        CellType::Armor => 5,
        CellType::Stem => 6,
    }
}

fn brain_window(ctx: &egui::Context, sim: &mut SimState, st: &mut UiState, rec: &BrainRecorder, t: f32) {
    let Some(sel) = sim.selected.as_ref() else { return };
    let world = &sim.world;
    let Some(anchor) = world.resolve(sel.anchor) else { return };
    let genome = world.genome(anchor.genome);
    let members = sel.members.clone();
    let focus = sel.focus;
    let mut new_focus: Option<CellRef> = None;
    let screen = ctx.content_rect();

    egui::Window::new("Нервная система организма")
        .default_pos([screen.right() - 572.0, 12.0])
        .default_width(560.0)
        .show(ctx, |ui| {
            // --- сводка
            let mut counts = [0u32; NUM_TYPES];
            let mut syn = 0usize;
            let mut energy = 0.0;
            for &m in &members {
                let c = &world.cells[m as usize];
                counts[c.kind as usize] += 1;
                syn += c.syn.len();
                energy += c.energy;
            }
            ui.label(format!(
                "Линия #{} · поколение {} · клеток {} · синапсов {} · энергия {:.1}",
                genome.id,
                genome.generation,
                members.len(),
                syn,
                energy
            ));
            ui.horizontal_wrapped(|ui| {
                for t in CellType::ALL {
                    if counts[t as usize] > 0 {
                        ui.colored_label(type_color(t), format!("• {} {}", t.name(), counts[t as usize]));
                    }
                }
            });
            if world.params.body_plan > 0 && !genome.plan.0.is_empty() {
                body_plan(ui, world, &genome.plan, &members);
            }
            ui.horizontal(|ui| {
                ui.radio_value(&mut st.circle_layout, false, "Анатомия");
                ui.radio_value(&mut st.circle_layout, true, "Схема (по типам)");
            });

            // --- коннектом
            let (resp, painter) = ui.allocate_painter(vec2(ui.available_width(), 330.0), Sense::click());
            let rect = resp.rect;
            painter.rect_filled(rect, 4.0, Color32::from_rgb(7, 9, 14));
            let ws = world.params.world_size;
            let mut map: HashMap<u32, Pos2> = HashMap::with_capacity(members.len());
            let inner = rect.shrink(18.0);
            let node_scale;
            if st.circle_layout {
                let mut ordered = members.clone();
                ordered.sort_by_key(|&m| (type_rank(world.cells[m as usize].kind), m));
                let n = ordered.len().max(1) as f32;
                let rad = inner.width().min(inner.height()) * 0.47;
                for (k, &m) in ordered.iter().enumerate() {
                    let a = k as f32 / n * TAU - TAU / 4.0;
                    map.insert(m, inner.center() + vec2(a.cos(), a.sin()) * rad);
                }
                node_scale = (rad * TAU / n / 12.0).clamp(0.35, 1.0);
            } else {
                let rel: Vec<bevy::math::Vec2> =
                    members.iter().map(|&m| wrap_delta(world.cells[m as usize].pos - anchor.pos, ws)).collect();
                let (mut lo, mut hi) = (bevy::math::Vec2::splat(f32::MAX), bevy::math::Vec2::splat(f32::MIN));
                for r in &rel {
                    lo = lo.min(*r);
                    hi = hi.max(*r);
                }
                let span = (hi - lo).max(bevy::math::Vec2::splat(20.0));
                let k = (inner.width() / span.x).min(inner.height() / span.y).min(14.0);
                let mid = (lo + hi) * 0.5;
                for (&m, r) in members.iter().zip(&rel) {
                    let d = (*r - mid) * k;
                    map.insert(m, inner.center() + vec2(d.x, -d.y));
                }
                node_scale = (k / 3.0).clamp(0.35, 1.6);
            }
            // рёбра
            for &m in &members {
                let c = &world.cells[m as usize];
                let Some(&pb) = map.get(&m) else { continue };
                for s in &c.syn {
                    let Some(pre) = world.resolve(s.pre) else { continue };
                    let Some(&pa) = map.get(&s.pre.idx) else { continue };
                    let fresh = s.born > 0 && world.tick.saturating_sub(s.born) < 400;
                    let a = ((s.w.abs() * 0.3).min(1.0) * (0.35 + 0.65 * pre.act.abs()) * 255.0) as u8;
                    let col = if fresh {
                        Color32::from_rgb(90, 255, 130)
                    } else if s.w >= 0.0 {
                        Color32::from_rgba_unmultiplied(255, 150, 60, a.max(30))
                    } else {
                        Color32::from_rgba_unmultiplied(90, 150, 255, a.max(30))
                    };
                    let width = if fresh { 2.0 } else { 0.6 + s.w.abs().min(3.0) * 0.5 };
                    painter.line_segment([pa, pb], Stroke::new(width, col));
                    // стрелочка у постсинаптической клетки
                    let dir = (pb - pa).normalized();
                    let tip = pb - dir * 5.0 * node_scale.max(0.6);
                    let side = vec2(-dir.y, dir.x) * 2.5;
                    painter.line_segment([tip, tip - dir * 4.0 + side], Stroke::new(width.min(1.5), col));
                    painter.line_segment([tip, tip - dir * 4.0 - side], Stroke::new(width.min(1.5), col));
                    if pre.act > 0.2 {
                        let h = (s.pre.idx as f32 * 0.618 + m as f32 * 0.317).fract();
                        let f = (t * 1.3 + h).fract();
                        let p = pa + (pb - pa) * f;
                        painter.circle_filled(p, 1.8, Color32::from_rgba_unmultiplied(255, 240, 200, (pre.act * 255.0) as u8));
                    }
                }
            }
            // узлы
            let hover = resp.hover_pos();
            let mut hovered: Option<u32> = None;
            let mut best = 10.0f32;
            for &m in &members {
                let c = &world.cells[m as usize];
                let p = map[&m];
                let base = type_rgb8(c.kind);
                let lum = if c.kind.is_neural() { 0.35 + 0.65 * c.act.max(0.0) } else { 0.45 };
                let fill = Color32::from_rgb(
                    (base[0] as f32 * lum) as u8,
                    (base[1] as f32 * lum) as u8,
                    (base[2] as f32 * lum) as u8,
                );
                let r = (if c.kind.is_neural() { 4.5 } else { 3.0 }) * node_scale;
                if c.kind.is_neural() && c.act > 0.4 {
                    painter.circle_filled(p, r * 2.2, Color32::from_rgba_unmultiplied(base[0], base[1], base[2], (c.act * 60.0) as u8));
                }
                painter.circle_filled(p, r, fill);
                if c.act < -0.2 {
                    painter.circle_stroke(p, r + 1.0, Stroke::new(1.2, Color32::from_rgb(80, 140, 255)));
                }
                if world.tick.saturating_sub(c.last_prune_tick) < 60 && c.last_prune_tick > 0 {
                    painter.circle_stroke(p, r + 2.5, Stroke::new(1.0, Color32::from_rgb(255, 70, 70)));
                }
                if focus.is_some_and(|f| f.idx == m) {
                    painter.circle_stroke(p, r + 3.5, Stroke::new(1.5, Color32::WHITE));
                }
                if let Some(h) = hover {
                    let d = h.distance(p);
                    if d < best {
                        best = d;
                        hovered = Some(m);
                    }
                }
            }
            painter.text(
                rect.left_bottom() + vec2(6.0, -4.0),
                Align2::LEFT_BOTTOM,
                "оранж. — возбуждение · синий — торможение · зелёный — новый синапс · красное кольцо — обрезка",
                FontId::proportional(10.0),
                Color32::from_gray(120),
            );
            if let Some(m) = hovered {
                let c = &world.cells[m as usize];
                resp.clone().on_hover_ui_at_pointer(|ui| {
                    ui.label(format!("#{m} {} · акт {:+.2} · E {:.2} · вх. синапсов {}", c.kind.name(), c.act, c.energy, c.syn.len()));
                });
                if resp.clicked() {
                    new_focus = Some(world.cell_ref(m));
                }
            }

            // --- растр активности
            ui.add_space(4.0);
            ui.label(egui::RichText::new("Активность клеток во времени (строка = клетка, сверху сенсоры → нейроны → моторы → рты)").small());
            if !rec.history.is_empty() && !rec.rows.is_empty() {
                let order = rec.display_order();
                let rows = order.len();
                if st.raster.is_none() || st.raster_version != rec.version {
                    let mut img = egui::ColorImage::filled([COLS, rows], Color32::from_rgb(10, 10, 14));
                    let cols = rec.history.len();
                    for (x, colv) in rec.history.iter().enumerate() {
                        let xo = COLS - cols + x;
                        for (y, &ri) in order.iter().enumerate() {
                            let a = colv.get(ri).copied().unwrap_or(f32::NAN);
                            img.pixels[y * COLS + xo] = c32(activity_rgb8(a));
                        }
                    }
                    match &mut st.raster {
                        Some(h) => h.set(img, egui::TextureOptions::NEAREST),
                        None => st.raster = Some(ctx.load_texture("raster", img, egui::TextureOptions::NEAREST)),
                    }
                    st.raster_version = rec.version;
                }
                if let Some(tex) = &st.raster {
                    let h = (rows as f32 * 3.0).clamp(40.0, 260.0);
                    let (resp, painter) = ui.allocate_painter(vec2(ui.available_width(), h), Sense::hover());
                    let r = resp.rect;
                    let img_rect = Rect::from_min_max(r.min + vec2(6.0, 0.0), r.max);
                    painter.image(tex.id(), img_rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                    let rh = r.height() / rows as f32;
                    for (y, &ri) in order.iter().enumerate() {
                        let y0 = r.top() + y as f32 * rh;
                        painter.rect_filled(
                            Rect::from_min_size(pos2(r.left(), y0), vec2(4.0, rh.max(1.0))),
                            0.0,
                            type_color(rec.kinds[ri]),
                        );
                    }
                }
            }

            // --- инспектор клетки
            if let Some(fc) = focus.and_then(|f| world.resolve(f).map(|c| (f, c))) {
                let (fref, c) = fc;
                ui.separator();
                ui.horizontal(|ui| {
                    ui.colored_label(type_color(c.kind), format!("• Клетка #{} — {}", fref.idx, c.kind.name()));
                    ui.label(format!("возраст {} · энергия {:.2} · акт {:+.2}", c.age, c.energy, c.act));
                });
                if c.kind == CellType::Sensor {
                    ui.label(format!("стимул {:+.2}", c.stim));
                }
                if let Some(node) = world.brain_of(c).map(|b| &b.nodes[c.slot as usize]) {
                    if c.kind == CellType::Sensor {
                        let names = ["свет", "еда", "чужие впереди", "касание", "стена"];
                        let felt = names.iter().zip(node.sense).filter(|(_, v)| v.abs() >= 0.1);
                        let felt: Vec<_> = felt.map(|(n, v)| format!("{n} {v:+.1}")).collect();
                        ui.label(format!("чует: {}", if felt.is_empty() { "ничего".into() } else { felt.join(" · ") }));
                    }
                    if c.kind.is_neural() {
                        ui.label(format!("держит сигнал ~{:.0} тиков · сдвиг {:+.2}", 1.0 / node.rate, node.bias));
                    }
                }
                ui.horizontal(|ui| {
                    ui.label("морфогены");
                    for k in 0..MORPHO {
                        bar(ui, c.morpho[k]);
                    }
                    ui.label("память");
                    for k in 0..MEMORY {
                        bar(ui, c.memory[k]);
                    }
                });
                ui.label(format!(
                    "адгезия {:.2} · хочет делиться {:.2} · спора {:.2} · связей {}",
                    c.adhesion,
                    c.want_divide,
                    c.want_spore,
                    c.bonds.len()
                ));
                let mut syns: Vec<_> = c.syn.iter().collect();
                syns.sort_by(|a, b| b.w.abs().total_cmp(&a.w.abs()));
                egui::CollapsingHeader::new(format!("Входящие синапсы ({})", syns.len())).default_open(true).show(ui, |ui| {
                    for s in syns.iter().take(14) {
                        let pk = world.resolve(s.pre).map(|p| p.kind).unwrap_or(CellType::Stem);
                        ui.horizontal(|ui| {
                            ui.colored_label(type_color(pk), format!("← #{} {}", s.pre.idx, pk.name()));
                            bar(ui, (s.w / 4.0).clamp(-1.0, 1.0));
                            ui.label(format!("{:+.2}", s.w));
                            if s.born > 0 && world.tick.saturating_sub(s.born) < 400 {
                                ui.colored_label(Color32::from_rgb(90, 255, 130), "новый");
                            }
                        });
                    }
                });
            }

            egui::CollapsingHeader::new("Геном: обучение и рост мозга").default_open(false).show(ui, |ui| {
                let pl = genome.plasticity;
                ui.label(format!(
                    "Хебб: η={:.4}  A={:+.2} B={:+.2} C={:+.2} D={:+.3}",
                    pl[0], pl[1], pl[2], pl[3], pl[4]
                ));
                ui.label(format!(
                    "Рост синапсов: порог {:.3} · обрезка < {:.3} · макс. входов нейрона {} · аксон {:.0}",
                    genome.grow_threshold, genome.prune_threshold, genome.max_synapses, genome.axon_range
                ));
                if !genome.brain.nodes.is_empty() {
                    ui.label(format!("Врождённых связей: {}", genome.brain.wires.len()));
                }
                let tu = genome.sensor_tuning;
                ui.label(format!(
                    "Сенсоры: свет {:+.2} · еда {:+.2} · чужие впереди {:+.2} · касание {:+.2}",
                    tu[0], tu[1], tu[2], tu[3]
                ));
                ui.label(format!("Скорость мутаций {:.3} · родитель #{}", genome.mutation_rate, genome.parent));
            });
        });

    if let Some(f) = new_focus {
        if let Some(s) = sim.selected.as_mut() {
            s.focus = Some(f);
        }
    }
}

/// Чертёж тела из генома: закрашены выросшие клетки, контуром — те, которых пока не хватает.
fn body_plan(ui: &mut egui::Ui, world: &sim::World, plan: &sim::plan::Plan, members: &[u32]) {
    let mut grown = vec![false; plan.0.len()];
    for &m in members {
        if let Some(g) = grown.get_mut(world.cells[m as usize].slot as usize) {
            *g = true;
        }
    }
    let have = grown.iter().filter(|g| **g).count();
    let state = if have == grown.len() { "взрослый" } else { "растёт" };
    ui.horizontal(|ui| {
        let (resp, painter) = ui.allocate_painter(vec2(120.0, 90.0), Sense::hover());
        let rect = resp.rect;
        painter.rect_filled(rect, 4.0, Color32::from_rgb(7, 9, 14));
        let pts: Vec<_> = plan.0.iter().map(|s| s.pos()).collect();
        let (mut lo, mut hi) = (pts[0], pts[0]);
        for p in &pts {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let mid = (lo + hi) * 0.5;
        let size = hi - lo + sim::plan::SPACING * 1.4;
        let k = (rect.width() / size.x).min(rect.height() / size.y).min(2.2);
        for (i, p) in pts.iter().enumerate() {
            // В мире ось Y смотрит вверх, на экране — вниз.
            let at = rect.center() + vec2((p.x - mid.x) * k, (mid.y - p.y) * k);
            let r = sim::plan::SPACING * 0.45 * k;
            let color = type_color(plan.0[i].kind);
            if grown[i] {
                painter.circle_filled(at, r, color);
            } else {
                painter.circle_stroke(at, r, Stroke::new(1.0, color));
            }
        }
        ui.label(format!("Чертёж тела: {have} из {} клеток, {state}.\nПотомки растут по этому же чертежу.", grown.len()));
    });
}

fn bar(ui: &mut egui::Ui, v: f32) {
    let (resp, painter) = ui.allocate_painter(vec2(26.0, 10.0), Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 1.0, Color32::from_gray(30));
    let mid = r.center().x;
    let w = v.clamp(-1.0, 1.0) * r.width() * 0.5;
    let color = if v >= 0.0 { Color32::from_rgb(255, 160, 70) } else { Color32::from_rgb(90, 150, 255) };
    let rr = if w >= 0.0 {
        Rect::from_min_max(pos2(mid, r.top()), pos2(mid + w, r.bottom()))
    } else {
        Rect::from_min_max(pos2(mid + w, r.top()), pos2(mid, r.bottom()))
    };
    painter.rect_filled(rr, 0.0, color);
}
