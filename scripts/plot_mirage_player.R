# Slide-ready figures from the locked Mirage player-level predictions.
library(grid)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
run <- args[[1]]
dest <- file.path(run, "presentation")
data_file <- function(...) read.csv(file.path(run, ...), check.names = FALSE, encoding = "UTF-8")
scores <- data_file("analysis", "scores.csv")
choices <- data_file("analysis", "selection_steps.csv")
labels <- c(v1_logistic = "V1 逻辑回归", space_logistic = "空间逻辑回归", v1_mlp = "V1 小 MLP",
            player_pool = "选手池化 MLP", player_transformer = "选手 Transformer",
            player_no_xyz = "选手 Transformer · 去 XYZ")
font <- if (.Platform$OS.type == "windows") "Microsoft YaHei" else "Noto Sans CJK SC"
ink <- "#152D3A"
muted <- "#4E6774"
grid_tint <- "#DCE7EC"
blue <- "#255983"
teal <- "#007870"
plum <- "#77568C"
copper <- "#A55B36"
paper <- "#FBFDFE"

text_at <- function(value, x, y, size = 12, color = ink, bold = FALSE, just = "left", angle = 0) {
    grid.text(value, x, y, just = just, rot = angle,
              gp = gpar(fontfamily = font, fontsize = size, col = color,
                        fontface = if (bold) "bold" else "plain"))
}

rule <- function(x1, y1, x2, y2, color = grid_tint, width = 1, type = 1) {
    grid.segments(x1, y1, x2, y2, gp = gpar(col = color, lwd = width, lty = type))
}

path <- function(x, y, color, width = 2.4, type = 1) {
    grid.lines(x, y, gp = gpar(col = color, lwd = width, lty = type, lineend = "round"))
}

dot <- function(x, y, color, mm = 1.9) {
    grid.points(unit(x, "npc"), unit(y, "npc"), pch = 21, size = unit(mm, "mm"),
                gp = gpar(fill = color, col = "white", lwd = 1))
}

box <- function(left, right, bottom, top, fill) {
    grid.rect(left, bottom, right-left, top-bottom, just = c("left", "bottom"), gp = gpar(fill = fill, col = NA))
}

heading <- function(title, subtitle) {
    grid.newpage()
    box(0, 1, 0, 1, paper)
    text_at(title, .060, .921, 28, bold = TRUE)
    text_at(subtitle, .061, .854, 12.4, muted)
    rule(.061, .815, .939, .815)
}

legend_at <- function(label, x, y, color, type = 1) {
    rule(x, y, x+.024, y, color, 2.45, type)
    text_at(label, x+.030, y, 10.2, muted)
}

footer <- function(label) {
    rule(.061, .110, .939, .110)
    text_at(label, .061, .063, 10, muted)
}

axes <- function(bounds, xlim, ylim, xticks, yticks, xlabels = xticks, ylabels = yticks, size = 10) {
    x <- function(v) bounds[1] + (v - xlim[1])/diff(xlim)*(bounds[2] - bounds[1])
    y <- function(v) bounds[3] + (v - ylim[1])/diff(ylim)*(bounds[4] - bounds[3])
    rule(bounds[1], y(yticks), bounds[2], y(yticks))
    rule(bounds[1], bounds[3], bounds[2], bounds[3], muted, .85)
    text_at(xlabels, x(xticks), bounds[3]-.026, size, muted, just = "centre")
    text_at(ylabels, bounds[1]-.010, y(yticks), size, muted, just = "right")
    list(x = x, y = y)
}

save_figure <- function(name, plot) {
    png(file.path(dest, paste0(name, ".png")), width = 12.8, height = 7.2, units = "in", res = 180,
        type = "cairo", family = font)
    plot()
    invisible(dev.off())
    svg(file.path(dest, paste0(name, ".svg")), width = 12.8, height = 7.2, family = font)
    plot()
    invisible(dev.off())
}

matched <- function() {
    heading("逐选手状态能改善回合胜率吗？",
            "47 场训练 / 10 场 Bounty 与 EWC 外层评估 · 相同比赛与 tick · 神经网络为三个种子指标均值")
    rows <- scores[scores$cohort == "bounty_ewc" & scores$event == "all" &
                   scores$seed %in% c("det", "mean") & scores$model %in% names(labels), ]
    columns <- list(step_512 = c(.325, .387, .452, .548), selected = c(.654, .719, .782, .881))
    box(.061, .939, .681, .782, "#183644")
    text_at("模型", .076, .708, 11, "white", TRUE)
    text_at("参数量", .252, .708, 10.5, "white", TRUE, just = "centre")
    for (policy in names(columns)) {
        loc <- columns[[policy]]
        text_at(if (policy == "selected") "由 Cologne 内层选步" else "共同固定 512 步",
                mean(range(loc)), .755, 12, "white", TRUE, just = "centre")
        text_at(c("Log loss ↓", "Brier ↓", "AUC ↑", "Δ vs 逻辑回归"), loc, .708, 9.7,
                "white", TRUE, just = "centre")
    }
    for (i in seq_along(labels)) {
        arm <- names(labels)[i]
        top <- .681-(i-1)*.084
        center <- top-.042
        box(.061, .939, top-.084, top, if (i %% 2 == 0) "#F0F5F7" else "white")
        anywhere <- rows[rows$model == arm, ][1, ]
        text_at(labels[arm], .076, center, 10.9)
        text_at(format(anywhere$parameters_max, big.mark = ",", scientific = FALSE), .252, center,
                10, just = "centre")
        for (policy in names(columns)) {
            loc <- columns[[policy]]
            section <- rows[rows$policy == policy, ]
            row <- section[section$model == arm, ]
            best <- row$log_loss == min(section$log_loss)
            if (best) box(loc[1]-.025, loc[1]+.025, center-.017, center+.017, "#DDEFEA")
            text_at(sprintf("%.4f", row$log_loss), loc[1], center, 10.5, bold = best, just = "centre")
            text_at(sprintf("%.4f", c(row$brier, row$roc_auc)), loc[2:3], center, 10.3, just = "centre")
            if (arm == "v1_logistic") {
                text_at("基准", loc[4], center, 9.5, muted, just = "centre")
            } else {
                text_at(sprintf("%+.4f", row$delta_log_loss_vs_v1_logistic), loc[4], center+.015,
                        10.2, just = "centre")
                text_at(sprintf("[%+.4f, %+.4f]", row$ci95_low_vs_v1_logistic, row$ci95_high_vs_v1_logistic),
                        loc[4], center-.017, 8.4, muted, just = "centre")
            }
        }
    }
    footer("回合等权。Δ 为候选减 V1 逻辑回归的 log loss。括号为 2,000 次整场比赛配对重抽样的 95% 区间。")
}

effects <- function() {
    heading("空间距离、坐标与注意力的配对效果",
            "主指标为回合等权 log loss · 负差值表示左侧模型的损失更低 · 线段为整场比赛重抽样的 95% 区间")
    names <- c(spatial_vs_v1 = "空间逻辑回归 − V1 逻辑回归", attention_vs_pooling = "注意力 − 同输入池化 MLP",
               xyz_vs_no_xyz = "Transformer 加入逐选手 XYZ", best_player_vs_v1_logistic = "内层选出的选手模型 − V1 逻辑回归",
               best_player_vs_v1_mlp = "内层选出的选手模型 − V1 小 MLP")
    adapted <- data_file("analysis", "paired_contrasts.csv")
    data <- adapted[adapted$contrast %in% base::names(names) & adapted$event == "all" &
                    adapted$cohort %in% c("rolling", "observed_50") & adapted$seed %in% c("mean", "det"), ]
    ticks <- pretty(c(data$ci95_low, data$ci95_high, 0), n = 5)
    legend_at("固定 512 步", .070, .768, blue)
    legend_at("内层选步", .254, .768, teal)
    groups <- c(rolling = "34 场历史外层", observed_50 = "50 场回顾性复核")
    for (j in seq_along(groups)) {
        bounds <- if (j == 1) c(.365,.620) else c(.680,.927)
        x <- function(v) bounds[1]+(v-min(ticks))/diff(range(ticks))*diff(bounds)
        rule(x(ticks), .225, x(ticks), .674)
        rule(x(0), .225, x(0), .674, muted, 1.3, 3)
        text_at(groups[j], mean(bounds), .719, 13, bold = TRUE, just = "centre")
        for (i in seq_along(names)) {
            y <- .631-(i-1)*.087
            if (j == 1) text_at(names[i], .066, y, 10.8)
            rows <- data[data$cohort == base::names(groups)[j] & data$contrast == base::names(names)[i], ]
            if (base::names(names)[i] == "spatial_vs_v1") rows <- rows[rows$policy == "selected", ]
            for (k in seq_len(nrow(rows))) {
                row <- rows[k, ]
                color <- if (base::names(names)[i] == "spatial_vs_v1") muted else if (row$policy == "selected") teal else blue
                pos <- y + if (nrow(rows) == 1) 0 else if (row$policy == "selected") -.011 else .011
                rule(x(row$ci95_low), pos, x(row$ci95_high), pos, color, 1.9)
                dot(x(row$delta_log_loss), pos, color, 2.2)
            }
        }
        text_at(sprintf("%+.3f", ticks), x(ticks), .191, 8.6, muted, just = "centre")
    }
    footer("空间逻辑回归只有一个确定性拟合。50 场是此前已观察的数据，本次使用锁定的 47 场训练检查点。")
}

curves <- function() {
    trace <- data_file("folds", "bounty_ewc", "curves.csv")
    heading("首轮与全预算的训练及开发损失",
            "47 场拟合 / 10 场 Bounty 与 EWC 外层评估 · 训练每轮 292 步 · 每条线为三种子均值")
    arms <- c("v1_mlp", "player_pool", "player_transformer", "player_no_xyz")
    colors <- c(blue, teal, plum, copper)
    positions <- c(.071, .200, .382, .589)
    for (k in seq_along(arms)) legend_at(labels[arms[k]], positions[k], .769, colors[k])
    legend_at("训练", .806, .769, muted, 2)
    legend_at("开发", .881, .769, muted)
    fields <- c("train_log_loss", "development_log_loss")
    for (j in 1:2) {
        bounds <- if (j == 1) c(.112,.488,.245,.644) else c(.574,.935,.245,.644)
        limits <- if (j == 1) c(32, 1536) else c(32, 292)
        steps <- if (j == 1) c(32,512,1024,1536) else c(32,96,160,224,292)
        subset <- trace[trace$step >= limits[1] & trace$step <= limits[2], ]
        series <- lapply(arms, function(a) {
            r <- subset[subset$model == a, ]
            aggregate(r[fields], list(step = r$step), mean)
        })
        ticks <- pretty(unlist(lapply(series, function(s) unlist(s[fields]))), n = 5)
        coord <- axes(bounds, limits, range(ticks), steps, ticks, ylabels = sprintf("%.3f", ticks))
        text_at(if (j == 1) "完整预算" else "第 1 轮放大", bounds[1], .701, 13.2, bold = TRUE)
        for (k in seq_along(arms)) {
            s <- series[[k]]
            path(coord$x(s$step), coord$y(s$train_log_loss), colors[k], 1.65, 2)
            path(coord$x(s$step), coord$y(s$development_log_loss), colors[k])
            chosen <- choices$step[choices$fold == "bounty_ewc" & choices$model == arms[k]]
            sel <- s[s$step == chosen, ]
            if (nrow(sel)) dot(coord$x(sel$step), coord$y(sel$development_log_loss), colors[k], 2.7)
        }
    }
    text_at("回合等权 log loss", .032, .447, 11, muted, just = "centre", angle = 90)
    text_at("累计优化器步数", .523, .167, 11, muted, just = "centre")
    footer("实心点为更早的 Cologne 折选中的检查点。评估以 eval 模式计算，纵轴范围按面板设置。")
}

timeline <- function() {
    round <- data_file("presentation", "round_timeline.csv")
    events <- data_file("presentation", "round_events.csv")
    heading("同一回合的三条 CT 胜率曲线",
            "FaZe vs The MongolZ · BLAST Bounty S2 Finals · Mirage 第 9 回合 · 47 场训练")
    legend_at("V1 逻辑回归", .089, .766, blue)
    legend_at("选手池化 MLP", .259, .766, teal)
    legend_at("选手 Transformer", .430, .766, plum)
    text_at("seed 42 · 5 秒一次", .939, .766, 11, muted, just = "right")
    coord <- axes(c(.109,.937,.239,.656), c(0,130), c(0,1), seq(0,130,20), seq(0,1,.25),
                  ylabels = paste0(seq(0,100,25), "%"))
    markers <- c(first_kill = "首杀", plant = "下包", last_t_kill = "击倒最后一名 T", defuse = "拆包 · CT 赢")
    for (i in which(events$event %in% names(markers))) {
        tag <- events$event[i]
        t <- events$elapsed_seconds[i]
        x <- coord$x(t)
        terminal <- tag == "defuse"
        rule(x, .239, x, .670, "#91A7B2", 1, 3)
        text_at(sprintf("%.2f 秒  %s", t, markers[tag]), x+if (terminal) .010 else 0,
                if (tag == "last_t_kill") .721 else .698, 9.5, muted, just = if (terminal) "right" else "centre")
    }
    for (k in 1:3) {
        probability <- round[[c("logistic", "pooled_mlp", "transformer")[k]]]
        x <- coord$x(round$elapsed_seconds)
        y <- coord$y(probability)
        color <- c(blue, teal, plum)[k]
        path(x, y, color)
        dot(x, y, color, 1.70)
    }
    text_at("CT 胜率", .033, .450, 11, muted, just = "centre", angle = 90)
    text_at("冻结结束后的时间（秒）", .522, .161, 11, muted, just = "centre")
    footer("沿用原展示的 26 个预测 tick。原始 .dem 核实了事件。两种选手模型使用更早的 Cologne 折选出的步数。")
}

save_figure("matched_results", matched)
save_figure("paired_effects", effects)
save_figure("learning_curves", curves)
save_figure("ct_win_timeline", timeline)
