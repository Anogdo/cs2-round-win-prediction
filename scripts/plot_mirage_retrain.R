# Build slide-sized PNG and SVG figures with base R and grid.
library(grid)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
run <- args[[1]]
out <- file.path(run, "presentation")
csv <- function(...) read.csv(file.path(run, ...), check.names = FALSE, encoding = "UTF-8")

font <- if (.Platform$OS.type == "windows") "Microsoft YaHei" else "Noto Sans CJK SC"
ink <- "#142D3B"
muted <- "#536976"
grid_color <- "#DBE5EA"
page <- "#FCFDFE"
blue <- "#245886"
teal <- "#007B75"
amber <- "#A45330"
violet <- "#73598C"
model_names <- c(logistic = "逻辑回归", mlp1 = "小 MLP", original1 = "原规格 · 1 帧",
                 small1 = "小型 · 1 帧", small8 = "小型 · 最多 8 帧",
                 small1_d20 = "小型 · 1 帧，dropout 0.20", mlp8 = "小 MLP · 最多 8 帧")
model_colors <- c(original1 = blue, small1 = teal, small1_d20 = amber, small8 = violet)

txt <- function(label, x, y, size = 12, color = ink, weight = "plain",
                just = "left", rot = 0) {
    grid.text(label, x = x, y = y, just = just, rot = rot,
              gp = gpar(fontfamily = font, fontsize = size, col = color, fontface = weight))
}

rule <- function(x1, y1, x2, y2, color = grid_color, width = 1, type = 1) {
    grid.segments(x1, y1, x2, y2, gp = gpar(col = color, lwd = width, lty = type))
}

path <- function(x, y, color, width = 2.5, type = 1) {
    grid.lines(x, y, gp = gpar(col = color, lwd = width, lty = type, lineend = "round"))
}

box <- function(left, right, bottom, top, fill) {
    grid.rect(x = left, y = bottom, width = right-left, height = top-bottom,
              just = c("left", "bottom"), gp = gpar(col = NA, fill = fill))
}

heading <- function(title, subtitle) {
    grid.newpage()
    box(0, 1, 0, 1, page)
    txt(title, .060, .924, 28, weight = "bold")
    txt(subtitle, .061, .858, 12.5, muted)
    rule(.061, .820, .939, .820)
}

legend_item <- function(label, x, y, color, type = 1) {
    rule(x, y, x + .027, y, color, 2.5, type)
    txt(label, x + .033, y, 11, muted)
}

plot_axes <- function(bounds, xlim, ylim, xticks, yticks, xlabels = xticks,
                      ylabels = yticks, grid = TRUE, label_size = 10) {
    left <- bounds[1]; right <- bounds[2]; bottom <- bounds[3]; top <- bounds[4]
    x <- function(value) left + (value-xlim[1])/diff(xlim)*(right-left)
    y <- function(value) bottom + (value-ylim[1])/diff(ylim)*(top-bottom)
    if (grid) rule(left, y(yticks), right, y(yticks))
    rule(left, bottom, right, bottom, muted, .85)
    txt(xlabels, x(xticks), bottom - .028, label_size, muted, just = "centre")
    txt(ylabels, left - .011, y(yticks), label_size, muted, just = "right")
    list(x = x, y = y)
}

save_plot <- function(stem, draw) {
    png(file.path(out, paste0(stem, ".png")), width = 12.8, height = 7.2,
        units = "in", res = 180, type = "cairo", family = font)
    draw()
    invisible(dev.off())
    svg(file.path(out, paste0(stem, ".svg")), width = 12.8, height = 7.2, family = font)
    draw()
    invisible(dev.off())
}

timeline <- function() {
    round <- csv("presentation", "round_timeline.csv")
    events <- csv("presentation", "round_events.csv")
    heading("一回合内，CT 胜率怎样更新",
            "FaZe vs The MongolZ  ·  BLAST Bounty S2 Finals  ·  Mirage 第 9 回合")
    legend_item("逻辑回归", .100, .771, blue)
    legend_item("小型 Transformer · seed 42", .260, .771, teal)
    txt("47 场训练，点间隔 5 秒", .938, .771, 11, muted, just = "right")
    xmax <- ceiling(max(events$elapsed_seconds)/10)*10
    coord <- plot_axes(c(.107, .937, .243, .674), c(0, xmax), c(0, 1),
                       seq(0, xmax, by = 20), seq(0, 1, by = .25),
                       ylabels = paste0(seq(0, 100, 25), "%"))
    txt("CT 胜率", .036, .473, 11, muted, just = "centre", rot = 90)
    txt("冻结结束后的时间（秒）", .522, .171, 12, muted, just = "centre")
    marker_labels <- c(first_kill = "首杀", plant = "下包", last_t_kill = "CT 击倒最后一名 T",
                       defuse = "拆包 · CT 赢", round_end = "回合结束")
    for (i in which(events$event %in% names(marker_labels))) {
        kind <- events$event[i]
        time <- events$elapsed_seconds[i]
        x <- coord$x(time)
        terminal <- kind %in% c("defuse", "round_end")
        label_y <- if (kind == "last_t_kill") .728 else .704
        rule(x, .243, x, .682, "#94A8B1", .95, 3)
        txt(sprintf("%.2f 秒  %s", time, marker_labels[[kind]]),
            x + if (terminal) .014 else 0, label_y, 9.6, muted, just = if (terminal) "right" else "centre")
    }
    for (series in c("logistic", "transformer")) {
        color <- if (series == "logistic") blue else teal
        x <- coord$x(round$elapsed_seconds)
        y <- coord$y(round[[series]])
        path(x, y, color, 2.65)
        grid.points(unit(x, "npc"), unit(y, "npc"), pch = 21, size = unit(2.1, "mm"),
                    gp = gpar(col = "white", fill = color, lwd = .95))
    }
    rule(.061, .120, .939, .120)
    txt("事件来自原始 .dem。两条曲线在同一 tick 评分，预测到回合结束前。", .061, .077, 10.5, muted)
}

matched_table <- function() {
    dev <- csv("development_scores.csv")
    observed <- csv("retrospective", "scores.csv")
    subset_scores <- function(data, cohort) {
        rows <- data[data$cohort == cohort & data$event == "all" &
                     ((data$seed == "mean" & data$schedule == "selected") | data$model == "logistic"), ]
        rows[match(intersect(names(model_names), rows$model), rows$model), ]
    }
    main <- subset_scores(dev, "bounty_ewc")
    later <- subset_scores(observed, "observed_50")
    heading("同一批训练比赛，哪个模型的胜率更可靠？",
            "47 场训练 · 相同的 47 个 V1 特征与预测 tick · 3 个种子的指标平均")
    draw_panel <- function(rows, left, right, title, subtitle) {
        width <- right-left
        col <- left + width * c(.026, .412, .553, .682, .865)
        txt(title, col[1], .764, 16, weight = "bold")
        txt(subtitle, col[1], .719, 10.6, muted)
        box(left, right, .639, .686, "#183545")
        txt("模型", col[1], .662, 10.5, "white", "bold")
        txt(c("Log loss ↓", "Brier ↓", "AUC ↑", "Δ vs 逻辑回归"), col[-1], .662,
            9.5, "white", "bold", just = "centre")
        row_height <- .480 / nrow(rows)
        for (i in seq_len(nrow(rows))) {
            r <- rows[i, ]
            bottom <- .639 - i*row_height
            center <- bottom + row_height/2
            is_best <- r$log_loss == min(rows$log_loss)
            fill <- if (is_best) "#E2F1EE" else if (i %% 2 == 0) "#F1F5F7" else "#FFFFFF"
            box(left, right, bottom, bottom + row_height, fill)
            label <- model_names[[r$model]]
            if (r$model == "small1_d20") label <- "小型 · dropout 0.20"
            txt(label, col[1], center, 9.8, weight = if (is_best) "bold" else "plain")
            txt(sprintf("%.4f", r$log_loss), col[2], center, 10.7, just = "centre",
                weight = if (is_best) "bold" else "plain")
            txt(sprintf("%.4f", c(r$brier_score, r$roc_auc)), col[3:4], center, 10.7,
                just = "centre")
            if (r$model == "logistic") {
                txt("基准", col[5], center, 9.5, muted, just = "centre")
            } else {
                ygap <- min(.017, row_height/4)
                txt(sprintf("%+.4f", r$delta_vs_logistic), col[5], center + ygap, 10, ink, just = "centre")
                txt(sprintf("[%+.4f, %+.4f]", r$ci95_low, r$ci95_high),
                    col[5], center - ygap, 8.2, muted, just = "centre")
            }
        }
    }
    draw_panel(main, .060, .485, "历史开发 · 10 场", "Bounty / EWC，参与选轮")
    draw_panel(later, .515, .940, "回顾性复核 · 50 场", "已观察的 5 个较晚赛事，沿用锁定检查点")
    contrast <- csv("development_contrasts.csv")
    history <- contrast[contrast$cohort == "rolling" & contrast$event == "all" &
                        contrast$seed == "mean" & contrast$schedule == "epoch_2" &
                        contrast$comparison == "history_minus_current", ]
    rule(.061, .132, .939, .132)
    txt(sprintf("历史消融 · 34 场开发固定第 2 轮，最多 8 帧减 1 帧为 %+.4f [%+.4f, %+.4f]",
                history$delta_log_loss, history$ci95_low, history$ci95_high), .061, .102, 10.2, ink)
    txt("原规格和小型为 Transformer。Δ 为回合等权 log loss 差值，负值较好。95% 区间按比赛配对重抽样。",
        .061, .060, 9.8, muted)
}

mean_curves <- function(rows, metric) {
    counts <- table(rows$optimizer_steps)
    common <- as.numeric(names(counts[counts == 3]))
    rows <- rows[rows$optimizer_steps %in% common, ]
    aggregate(rows[[metric]], list(steps = rows$optimizer_steps), mean)
}

curves <- function() {
    all <- csv("folds", "bounty_ewc", "curves.csv")
    arms <- c("original1", "small1", "small1_d20")
    step <- unique(all$optimizer_steps[all$phase == "epoch" & all$epoch == 1])
    scores <- csv("development_scores.csv")
    baseline <- scores$log_loss[scores$cohort == "bounty_ewc" & scores$event == "all" &
                                scores$model == "logistic"]
    all <- all[all$model %in% arms, ]
    heading("训练损失下降后，开发损失何时回升？",
            sprintf("47 场训练 / 10 场 Bounty 与 EWC 开发 · seed 42、7、2026 的均值 · 每轮 %s 次更新", step))
    legend_item("原规格", .080, .773, blue)
    legend_item("小型", .214, .773, teal)
    legend_item("小型 + dropout 0.20", .332, .773, amber)
    legend_item("训练损失", .556, .773, muted, 2)
    legend_item("开发损失", .686, .773, muted)
    legend_item("逻辑回归（开发）", .812, .773, muted, 3)
    draw_panel <- function(rows, bounds, what, xticks, labels, show_train) {
        left <- bounds[1]; right <- bounds[2]
        txt(what, left, .705, 13, weight = "bold")
        values <- lapply(arms, function(arm) {
            pick <- rows[rows$model == arm, ]
            list(dev = mean_curves(pick, "development_log_loss"),
                 train = mean_curves(pick, "train_log_loss"))
        })
        observed <- unlist(lapply(values, function(v) c(v$dev$x, if (show_train) v$train$x)))
        yrange <- range(pretty(range(c(observed, baseline)), n = 4))
        yticks <- pretty(yrange, n = 4)
        loc <- plot_axes(bounds, range(xticks), yrange, xticks, yticks, labels,
                        sprintf(if (show_train) "%.2f" else "%.3f", yticks))
        rule(left, loc$y(baseline), right, loc$y(baseline), muted, 1.5, 3)
        for (i in seq_along(values)) {
            v <- values[[i]]
            color <- model_colors[[arms[i]]]
            if (show_train) path(loc$x(v$train$steps), loc$y(v$train$x), color, 2, 2)
            path(loc$x(v$dev$steps), loc$y(v$dev$x), color)
            grid.points(unit(loc$x(v$dev$steps), "npc"), unit(loc$y(v$dev$x), "npc"),
                        pch = 21, size = unit(1.8, "mm"),
                        gp = gpar(fill = color, col = "white", lwd = .9))
        }
    }
    common_epochs <- 1:6
    draw_panel(all[all$phase == "epoch" & all$epoch %in% common_epochs, ],
               c(.110, .509, .242, .648), "完整轮次 1–6", common_epochs*step, common_epochs, TRUE)
    early <- all[all$epoch == 1, ]
    xticks <- c(32, 96, 160, 224, step)
    draw_panel(early, c(.605, .931, .242, .648), "第 1 轮的开发损失", xticks, xticks, FALSE)
    txt("回合等权 log loss", .044, .465, 10.8, muted, just = "centre", rot = 90)
    txt("训练轮次", .309, .166, 11, muted, just = "centre")
    txt("累计优化器步数", .768, .166, 11, muted, just = "centre")
    rule(.061, .121, .939, .121)
    txt("曲线展示所有种子共有的检查点。按各自开发损失最低点选轮，达到耐心阈值后停止训练。",
        .061, .077, 10.6, muted)
}

event_curves <- function() {
    cohorts <- list(may = c("pgl-astana-2026", "iem-atlanta-2026"),
                    cologne = "iem-cologne-major-2026",
                    bounty_ewc = c("blast-bounty-2026-season-2-finals", "esports-world-cup-2026"),
                    porto = "blast-open-porto-2026")
    labels <- c("Astana · 7 场", "Atlanta · 1 场", "Cologne · 14 场",
                "Bounty · 3 场", "EWC · 7 场", "Porto · 2 场")
    arms <- c("original1", "small1", "small8")
    heading("按赛事核对开发曲线", "每条线为三个种子在该赛事的平均 log loss。细线显示各个种子。")
    legend_item("原规格 · 1 帧", .080, .772, blue)
    legend_item("小型 · 1 帧", .289, .772, teal)
    legend_item("小型 · 最多 8 帧", .474, .772, violet)
    i <- 0
    for (fold in names(cohorts)) {
        data <- csv("folds", fold, "curves.csv")
        data <- data[data$phase == "epoch" & data$epoch %in% 1:6 & data$model %in% arms, ]
        for (event in cohorts[[fold]]) {
            i <- i + 1
            col <- (i-1) %% 3
            row <- (i-1) %/% 3
            x <- .105 + col*.299
            y <- .493 - row*.323
            metric <- paste0("dev_", event)
            yticks <- pretty(data[[metric]], n = 3)
            txt(labels[i], x, y + .238, 12, weight = "bold")
            loc <- plot_axes(c(x, x + .218, y, y + .203), c(1, 6), range(yticks), 1:6, yticks,
                            ylabels = sprintf("%.2f", yticks), label_size = 8.5)
            for (arm in arms) {
                series <- data[data$model == arm, ]
                color <- model_colors[[arm]]
                for (seed in c(42, 7, 2026)) {
                    trace <- series[series$seed == seed, ]
                    path(loc$x(trace$epoch), loc$y(trace[[metric]]), adjustcolor(color, .27), 1.2)
                }
                mean <- aggregate(series[[metric]], list(epoch = series$epoch), mean)
                path(loc$x(mean$epoch), loc$y(mean$x), color, 2.2)
            }
        }
    }
    txt("训练轮次", .516, .093, 11, muted, just = "centre")
    txt("各面板使用该赛事的纵轴范围。", .061, .048, 10.5, muted)
}

save_plot("ct_win_timeline", timeline)
save_plot("matched_results", matched_table)
save_plot("learning_curves", curves)
save_plot("development_by_event", event_curves)
