# Fine-Gray coefficients from survival::finegray + coxph, for the Python check in tests/test_predict.py.
# Usage: Rscript finegray_check.R input.csv output.csv
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
d$ev <- factor(d$event, levels = c("censor", "a", "b"))
fg <- finegray(Surv(time, ev) ~ ., data = d[, c("time", "ev", "x", "g")], etype = "a")
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ x + g, data = fg, weights = fgwt)
write.csv(data.frame(term = names(coef(fit)), coef = unname(coef(fit))), args[2], row.names = FALSE)
