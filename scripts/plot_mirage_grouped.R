# Slide-ready figures from the locked grouped-study tables. Base R and grid only.
library(grid)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
run <- args[[1]]
out <- file.path(run, "presentation")
read_table <- function(...) read.csv(file.path(run, ...), check.names = FALSE, encoding = "UTF-8")
scores <- read_table("analysis", "scores.csv")
contrasts <- read_table("analysis", "paired_contrasts.csv")
choices <- read_table("analysis", "selection_steps.csv")
calibration <- read_table("analysis", "calibration.csv")

font <- if (.Platform$OS.type == "windows") "Microsoft YaHei" else "Noto Sans CJK SC"
ink <- "#142D3B"
muted <- "#536976"
grid_color <- "#DBE5EA"
paper <- "#FCFDFE"
blue <- "#245886"
teal <- "#007B75"
amber <- "#A45330"
violet <- "#73598C"
names_model <- c(logistic = "逻辑回归", mlp1 = "小 MLP", small_fixed = "单 token · 固定",
                 small_warm = "单 token · 调度", group_fixed = "四 token · 固定",
                 group_warm = "四 token · 调度", group_mlp = "分组 MLP",
                 group_hist = "四 token + 历史", group_mlp_hist = "分组 MLP + 历史",
                 best_group = "内层选出的四 token")

txt <- function(label, x, y, size = 12, color = ink, bold = FALSE, just = "left", rot = 0) {
    grid.text(label, x, y, just = just, rot = rot,
              gp = gpar(fontfamily = font, fontsize = size, col = color,
                        fontface = if (bold) "bold" else "plain"))
}

rule <- function(x1, y1, x2, y2, color = grid_color, width = 1, type = 1) {
    grid.segments(x1, y1, x2, y2, gp = gpar(col = color, lwd = width, lty = type))
}

line <- function(x, y, color, width = 2.4, type = 1) {
    grid.lines(x, y, gp = gpar(col = color, lwd = width, lty = type, lineend = "round"))
}

points <- function(x, y, color, mm = 1.9, fill = color) {
    grid.points(unit(x, "npc"), unit(y, "npc"), pch = 21, size = unit(mm, "mm"),
                gp = gpar(fill = fill, col = if (fill == color) "white" else color, lwd = 1.1))
}

box <- function(left, right, bottom, top, fill) {
    grid.rect(left, bottom, right-left, top-bottom, just = c("left", "bottom"),
              gp = gpar(col = NA, fill = fill))
}

heading <- function(title, subtitle) {
    grid.newpage()
    box(0, 1, 0, 1, paper)
    txt(title, .060, .922, 28, bold = TRUE)
    txt(subtitle, .061, .855, 12.4, muted)
    rule(.061, .816, .939, .816)
}

legend_item <- function(label, x, y, color, type = 1) {
    rule(x, y, x + .025, y, color, 2.3, type)
    txt(label, x + .031, y, 10.5, muted)
}

footer <- function(label) {
    rule(.061, .105, .939, .105)
    txt(label, .061, .062, 10, muted)
}

axes <- function(bounds, xlim, ylim, xticks, yticks, xlabels = xticks, ylabels = yticks, size = 9) {
    left <- bounds[1]
    right <- bounds[2]
    bottom <- bounds[3]
    top <- bounds[4]
    x <- function(v) left + (v-xlim[1])/diff(xlim)*(right-left)
    y <- function(v) bottom + (v-ylim[1])/diff(ylim)*(top-bottom)
    rule(left, y(yticks), right, y(yticks))
    rule(left, bottom, right, bottom, muted, .85)
    txt(xlabels, x(xticks), bottom-.023, size, muted, just = "centre")
    txt(ylabels, left-.008, y(yticks), size, muted, just = "right")
    list(x = x, y = y)
}

save_figure <- function(stem, draw) {
    png(file.path(out, paste0(stem, ".png")), width = 12.8, height = 7.2, units = "in",
        res = 180, type = "cairo", family = font)
    draw()
    invisible(dev.off())
    svg(file.path(out, paste0(stem, ".svg")), width = 12.8, height = 7.2, family = font)
    draw()
    invisible(dev.off())
}

matched_table <- function() {
    heading("同训练集下，四 token 改善了概率预测吗？",
            "47 场训练 · 10 场 Bounty / EWC 外层评估 · 步数由更早的 Cologne 折选定 · 三种子指标均值")
    rows <- scores[scores$cohort == "bounty_ewc" & scores$event == "all" & scores$policy == "selected" &
                   scores$seed %in% c("det", "mean") & scores$model != "best_group", ]
    rows <- rows[match(intersect(names(names_model), rows$model), rows$model), ]
    cols <- c(.080, .258, .349, .425, .495, .600, .738, .874)
    box(.060, .940, .718, .777, "#183545")
    txt("模型", cols[1], .747, 10.8, "white", TRUE)
    txt(c("参数量", "Log loss ↓", "Brier ↓", "AUC ↑", "Δ vs 逻辑回归", "Δ vs 原单 token", "Δ vs 分组 MLP"),
        cols[-1], .747, 10.3, "white", TRUE, just = "centre")
    height <- .583/nrow(rows)
    for (i in seq_len(nrow(rows))) {
        row <- rows[i, ]
        bottom <- .718 - i*height
        y <- bottom + height/2
        best <- row$log_loss == min(rows$log_loss)
        fill <- if (best) "#E2F1EE" else if (i %% 2 == 0) "#EFF4F6" else "white"
        box(.060, .940, bottom, bottom+height, fill)
        txt(names_model[[row$model]], cols[1], y, 11, bold = best)
        values <- c(format(row$parameters_max, big.mark = ",", scientific = FALSE), sprintf("%.4f", row$log_loss),
                    sprintf("%.4f", row$brier), sprintf("%.4f", row$roc_auc))
        txt(values, cols[2:5], y, 10.3, just = "centre")
        for (j in seq_along(c("logistic", "small_fixed", "group_mlp"))) {
            ref <- c("logistic", "small_fixed", "group_mlp")[j]
            x <- cols[j+5]
            if (row$model == ref) {
                txt("基准", x, y, 9, muted, just = "centre")
            } else {
                txt(sprintf("%+.4f", row[[paste0("delta_log_loss_vs_", ref)]]),
                    x, y+.013, 9.9, just = "centre")
                txt(sprintf("[%+.4f, %+.4f]", row[[paste0("ci95_low_vs_", ref)]],
                            row[[paste0("ci95_high_vs_", ref)]]), x, y-.015, 8.2, muted, just = "centre")
            }
        }
    }
    footer("单和四 token 为 Transformer。回合等权，Δ 为 log loss，95% 区间按比赛配对。历史变体加 9 列。")
}

effect_figure <- function() {
    heading("固定预算下，各项改动有多大？",
            "统一取第 512 步，比较原始概率 · 负差值代表左侧候选的 log loss 更低 · 三个种子的评分均值")
    labels <- c(four_tokens = "四 token − 单 token", attention = "四 token − 分组 MLP",
                warmup_one_token = "单 token · 调度 − 固定", warmup_grouped = "四 token · 调度 − 固定",
                history_transformer = "四 token · 加历史 − V1", history_mlp = "分组 MLP · 加历史 − V1",
                attention_history = "带历史 · 四 token − 分组 MLP")
    groups <- c("rolling", "observed_50")
    colors <- c(blue, teal)
    rows <- contrasts[contrasts$cohort %in% groups & contrasts$event == "all" &
                      contrasts$seed == "mean" & contrasts$policy == "step_512", ]
    ticks <- pretty(c(rows$ci95_low, rows$ci95_high, 0), n = 5)
    left <- .340
    right <- .934
    x <- function(value) left+(value-min(ticks))/diff(range(ticks))*(right-left)
    legend_item("34 场历史外层", .070, .772, blue)
    legend_item("50 场回顾性复核", .269, .772, teal)
    rule(x(ticks), .222, x(ticks), .716)
    rule(x(0), .222, x(0), .716, "#6A7F8B", 1.4, 3)
    for (i in seq_along(labels)) {
        y <- .686-(i-1)*.071
        txt(labels[i], .070, y, 11)
        pane <- rows[rows$comparison == names(labels)[i], ]
        for (j in seq_along(groups)) {
            a <- pane[pane$cohort == groups[j], ]
            yy <- y + if (j == 1) .010 else -.010
            rule(x(a$ci95_low), yy, x(a$ci95_high), yy, colors[j], 1.7)
            points(x(a$delta_log_loss), yy, colors[j], 2.1)
        }
    }
    txt(sprintf("%+.3f", ticks), x(ticks), .196, 9.3, muted, just = "centre")
    txt("回合等权 log loss 差值", .639, .146, 10.7, muted, just = "centre")
    footer("同批次和相同优化器步数。50 场已在以往观察，新评分使用锁定的 47 场训练检查点。")
}

mean_trace <- function(data, metrics) {
    aggregate(data[, metrics, drop = FALSE], list(step = data$step), mean)
}

learning <- function() {
    trace <- read_table("folds", "bounty_ewc", "curves.csv")
    heading("固定学习率与 warmup 衰减的训练曲线",
            "47 场拟合 · Bounty/EWC 外层开发 · 每次 1,536 步 · 线为三个种子的均值")
    legend_item("固定 0.001", .087, .771, blue)
    legend_item("32 步 warmup → 余弦衰减", .247, .771, teal)
    legend_item("开发 log loss", .514, .771, muted)
    legend_item("训练 log loss", .683, .771, muted, 2)
    for (i in 1:2) {
        arm_names <- if (i == 1) c("small_fixed", "small_warm") else c("group_fixed", "group_warm")
        left <- .109 + (i-1)*.460
        right <- left+.350
        txt(if (i == 1) "原单 token Transformer" else "四 token Transformer", left, .713, 13.5, bold = TRUE)
        for (j in 1:2) {
            limits <- if (j == 1) c(32, 1536) else c(32, 292)
            step_ticks <- if (j == 1) c(32, 512, 1024, 1536) else c(32, 96, 160, 224, 292)
            bounds <- if (j == 1) c(left, right, .482, .678) else c(left, right, .180, .377)
            block <- trace[trace$model %in% arm_names & trace$step >= limits[1] & trace$step <= limits[2], ]
            metric_cols <- c("train_log_loss", "development_log_loss")
            curves <- lapply(arm_names, function(a) mean_trace(block[block$model == a, ], metric_cols))
            y_ticks <- pretty(unlist(lapply(curves, function(r) unlist(r[, metric_cols]))), n = 3)
            coords <- axes(bounds, limits, range(y_ticks), step_ticks, y_ticks, ylabels = sprintf("%.3f", y_ticks))
            for (k in 1:2) {
                r <- curves[[k]]
                color <- c(blue, teal)[k]
                line(coords$x(r$step), coords$y(r$train_log_loss), color, 1.75, 2)
                line(coords$x(r$step), coords$y(r$development_log_loss), color)
                pick <- choices$step[choices$fold == "bounty_ewc" & choices$model == arm_names[k]]
                idx <- which(r$step == pick)
                if (length(idx)) points(coords$x(pick), coords$y(r$development_log_loss[idx]), color, 3.0)
            }
        }
        txt("首轮 32–292 步", left, .411, 11, muted)
    }
    txt("累计优化器步数", .517, .128, 10.8, muted, just = "centre")
    footer("实心点是用更早的 Cologne 选中的步数。每轮结束都在 eval 模式记录训练和开发损失。")
}

crossfold_curves <- function() {
    heading("调度效果随外层赛事变化",
            "四个时间顺序外层折 · 相同的优化器步数预算 · 每线为三个种子的开发损失均值")
    arms <- c("small_fixed", "small_warm", "group_fixed", "group_warm")
    colors <- c(blue, teal, violet, amber)
    for (i in 1:4) legend_item(names_model[arms[i]], .072+(i-1)*.212, .766, colors[i])
    events <- c(may = "Astana / Atlanta · 8 场", cologne = "Cologne · 14 场",
                bounty_ewc = "Bounty / EWC · 10 场", porto = "Porto · 2 场")
    for (i in seq_along(events)) {
        data <- read_table("folds", names(events)[i], "curves.csv")
        data <- data[data$model %in% arms & data$step > 0, ]
        groups <- lapply(arms, function(a) mean_trace(data[data$model == a, ], "development_log_loss"))
        xleft <- .107+((i-1) %% 2)*.460
        y <- if (i <= 2) .479 else .167
        ticks <- pretty(unlist(lapply(groups, function(rows) rows$development_log_loss)), n = 3)
        coord <- axes(c(xleft, xleft+.352, y, y+.180), c(32, 1536), range(ticks), c(32,512,1024,1536),
                      ticks, ylabels = sprintf("%.3f", ticks))
        txt(events[i], xleft, y+.220, 12, bold = TRUE)
        for (j in seq_along(arms)) {
            g <- groups[[j]]
            line(coord$x(g$step), coord$y(g$development_log_loss), colors[j], 1.9)
        }
    }
    footer("横轴为优化器步数。各面板的纵轴范围按赛事设置。")
}

reliability_plot <- function() {
    heading("温度校准能让胜率更接近实际频率吗？",
            "34 场时间外层预测 · 每个模型的温度均由更早的历史折外 logits 拟合 · 十个等宽概率箱")
    bins <- read_table("analysis", "reliability_bins.csv")
    arm_names <- c("logistic", "mlp1", "small_fixed", "best_group")
    legend_item("校准前", .094, .769, blue)
    legend_item("校准后", .240, .769, teal)
    legend_item("预测等于实际频率", .386, .769, muted, 3)
    for (i in seq_along(arm_names)) {
        arm <- arm_names[i]
        left <- .086+(i-1)*.220
        right <- left+.186
        coord <- axes(c(left,right,.278,.624),c(0,1),c(0,1),c(0,.5,1),c(0,.5,1),
                      c("0%","50%","100%"),c("0%","50%","100%"),8.2)
        txt(names_model[[arm]], left, .678, 12, bold = TRUE)
        rule(coord$x(0),coord$y(0),coord$x(1),coord$y(1),muted,1.15,3)
        seed <- if (arm == "logistic") "det" else "42"
        v <- bins[bins$cohort == "rolling" & bins$event == "all" & bins$model == arm & bins$seed == seed, ]
        for (policy in c("selected", "calibrated")) {
            row <- v[v$policy == policy, ]
            color <- if (policy == "selected") blue else teal
            line(coord$x(row$mean_probability),coord$y(row$ct_win_frequency),color,2)
            points(coord$x(row$mean_probability),coord$y(row$ct_win_frequency),color,1.85)
        }
        mean_seed <- if (arm == "logistic") "det" else "mean"
        m <- calibration[calibration$cohort == "rolling" & calibration$event == "all" &
                         calibration$model == arm & calibration$seed == mean_seed, ]
        txt(sprintf("Δ log loss  %+.5f",m$delta_log_loss),left,.209,10.3)
        txt(sprintf("Δ Brier       %+.5f",m$delta_brier),left,.172,10.3)
    }
    txt("实际 CT 胜率", .029, .446, 11, muted, just = "centre", rot = 90)
    txt("每箱平均预测 CT 胜率", .514, .124, 10.3, muted, just = "centre")
    footer("线和点使用 seed 42，逻辑回归为确定性结果。Δ 先按种子评分再平均，负值较好。")
}

timeline <- function() {
    round <- read_table("presentation", "round_timeline.csv")
    events <- read_table("presentation", "round_events.csv")
    heading("同一个 Mirage 回合，三个模型如何更新胜率？",
            "FaZe vs The MongolZ  ·  BLAST Bounty S2 Finals  ·  第 9 回合 · 47 场训练")
    selected <- choices[choices$fold == "bounty_ewc" & tolower(as.character(choices$chosen_group)) == "true", ]
    legend_item("逻辑回归", .094, .765, blue)
    legend_item("原单 token", .246, .765, violet)
    name <- if (selected$model == "group_hist") "四 token + 轻量历史" else if (selected$model == "group_warm")
        "四 token · 调度" else "四 token · 固定"
    legend_item(name, .401, .765, teal)
    txt("seed 42 · 每隔 5 秒", .939, .765, 10.6, muted, just = "right")
    coord <- axes(c(.106,.939,.242,.665),c(0,130),c(0,1),seq(0,130,20),seq(0,1,.25),
                  ylabels = paste0(seq(0,100,25),"%"),size = 9.7)
    markers <- c(first_kill = "首杀", plant = "下包", last_t_kill = "击倒最后一名 T", defuse = "拆包 · CT 赢")
    for (i in which(events$event %in% names(markers))) {
        kind <- events$event[i]
        seconds <- events$elapsed_seconds[i]
        x <- coord$x(seconds)
        last <- kind == "defuse"
        rule(x,.242,x,.675,"#9AADB5",.95,3)
        txt(sprintf("%.2f 秒  %s",seconds,markers[kind]),x+if(last) .011 else 0,
            if (kind == "last_t_kill") .723 else .699,9.5,muted,just = if(last) "right" else "centre")
    }
    colors <- c(blue,violet,teal)
    for (i in 1:3) {
        a <- c("logistic_selected","one_token_selected","four_token_selected")[i]
        x <- coord$x(round$elapsed_seconds)
        y <- coord$y(round[[a]])
        line(x,y,colors[i],2.4)
        points(x,y,colors[i],1.70)
    }
    txt("CT 胜率",.037,.450,11,muted,just = "centre",rot = 90)
    txt("冻结结束后的时间（秒）",.519,.168,11,muted,just = "centre")
    footer("事件已从原始 .dem 核实。三条曲线显示校准前概率，四 token 的配置和步数在此赛事之前锁定。")
}

save_figure("matched_results", matched_table)
save_figure("fixed_step_effects", effect_figure)
save_figure("learning_curves", learning)
save_figure("crossfold_learning", crossfold_curves)
save_figure("reliability", reliability_plot)
save_figure("ct_win_timeline", timeline)
