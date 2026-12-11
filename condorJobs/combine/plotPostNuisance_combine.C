// CRonly pulls from the fit_b RooFitResult of a FitDiagnostics file. With the SR masked there is no S+B fit, so
// diffNuisances.py (which needs fit_s) cannot be used; the other pulls modes go through diffNuisances.py + PlotPulls.C.
//
// Started from Run2's bbDMlimitmodelrateParam_oneRP/plotPostNuisance_combine.C, which drew every floating parameter at
// its raw post-fit value and dropped values >= 10. That is a pull only for unit-Gaussian nuisances: the Poisson-type
// autoMCStats parameters showed up at their effective MC count (1, 3, or off the frame, or not at all) and the rateParams
// at their value (~1). Each kind is now drawn on its own scale:
//   constrained nuisances (in nuisances_prefit with a pre-fit error > 0):
//       pull = (theta - theta_pre) / sigma_pre, error = sigma_post / sigma_pre
//   Poisson-type autoMCStats parameters (prop_bin*, in nuisances_prefit with pre-fit value n_eff and no stored error):
//       pull = (theta - n_eff) / sqrt(n_eff), error = sigma_post / sqrt(n_eff)          (open blue marker)
//   unconstrained parameters (rateParams; not in nuisances_prefit): separate page(s), post-fit value +- error against
//       a line at the nominal value (rateParamNominal, 1 for every rateParam of the bbDM datacards)
// Output in outdir: pulls_<postfix>_<page>.{pdf,png,root} (perPage parameters per page) and
// pulls_<postfix>_rateParams_<page>.{pdf,png,root}. The values are also printed as a table.
// The lumi label is an explicit argument (Run2 looked it up from the file name).

#include <algorithm>
#include <cmath>
#include <vector>

struct PullEntry {
  TString name;
  double value, error;  // pull and its error (pulls), or post-fit value and error (rateParams)
  bool poisson;
};

static void drawHeader(TString lumiText, TString title) {
  TLatex t;
  t.SetNDC();
  t.SetTextFont(61); t.SetTextSize(0.06); t.DrawLatex(0.10, 0.915, "CMS");
  t.SetTextFont(52); t.SetTextSize(0.045); t.DrawLatex(0.185, 0.915, "Internal");
  t.SetTextFont(42); t.SetTextSize(0.04); t.DrawLatex(0.12, 0.85, title);
  if (lumiText.Length() > 0) { t.SetTextAlign(31); t.DrawLatex(0.97, 0.915, lumiText); }
}

static void savePage(TCanvas *c, TString outdir, TString stem) {
  for (const char *ext : {"pdf", "png", "root"}) c->SaveAs(TString::Format("%s/%s.%s", outdir.Data(), stem.Data(), ext));
}

// one histogram with one bin per parameter, used as frame (labels) and as the reference band
static TH1D *makeFrame(const std::vector<PullEntry> &e, size_t first, size_t last, TString name, double ymin, double ymax,
                       TString ytitle) {
  int nb = last - first;
  TH1D *h = new TH1D(name, "", nb, -0.5, nb - 0.5);
  for (int i = 0; i < nb; ++i) h->GetXaxis()->SetBinLabel(i + 1, e[first + i].name);
  h->SetStats(0);
  h->LabelsOption("v");
  h->GetXaxis()->SetLabelSize(nb > 60 ? 0.018 : 0.025);
  h->GetYaxis()->SetTitle(ytitle);
  h->GetYaxis()->SetTitleSize(0.045); h->GetYaxis()->SetTitleOffset(0.85); h->GetYaxis()->SetLabelSize(0.035);
  h->SetMinimum(ymin); h->SetMaximum(ymax);
  return h;
}

void plotPostNuisance_combine(TString mlfit = "fitDiagnostics_none.root", TString outdir = "", TString postfix = "CRonly",
                              TString lumiText = "", bool skipmu = true, double rateParamNominal = 1.0, int perPage = 90) {
  gROOT->SetBatch(true);
  TFile *file = TFile::Open(mlfit, "READ");
  if (!file || file->IsZombie()) { printf("cannot open %s\n", mlfit.Data()); return; }
  RooFitResult *fit_b = (RooFitResult *)file->Get("fit_b");
  if (!fit_b) { printf("no fit_b in %s\n", mlfit.Data()); return; }
  RooArgSet *prefit = (RooArgSet *)file->Get("nuisances_prefit");
  if (!prefit) printf("no nuisances_prefit in %s: every parameter is treated as unconstrained\n", mlfit.Data());

  std::vector<PullEntry> pulls, rates;
  printf("-------------------------------------------------------------------------------------------\n");
  printf("%-52s %-10s %18s %22s\n", "parameter", "kind", "pull +- error", "post-fit value");
  printf("-------------------------------------------------------------------------------------------\n");
  for (RooAbsArg *a : fit_b->floatParsFinal()) {
    RooRealVar *v = (RooRealVar *)a;
    TString name = v->GetName();
    if (skipmu && name == "r") continue;
    RooRealVar *pre = prefit ? (RooRealVar *)prefit->find(name) : nullptr;
    if (!pre) {
      rates.push_back({name, v->getVal(), v->getError(), false});
      printf("%-52s %-10s %18s %12.3f +- %6.3f\n", name.Data(), "unconstr.", "", v->getVal(), v->getError());
      continue;
    }
    double sigma = pre->getError();
    bool poisson = false;
    if (!(sigma > 0) && name.BeginsWith("prop_bin") && pre->getVal() > 0) { sigma = std::sqrt(pre->getVal()); poisson = true; }
    if (!(sigma > 0)) sigma = 1.0;  // constrained but no pre-fit error stored and not Poisson-type: unit width
    PullEntry e{name, (v->getVal() - pre->getVal()) / sigma, v->getError() / sigma, poisson};
    pulls.push_back(e);
    printf("%-52s %-10s %8.3f +- %6.3f %12.3f +- %6.3f\n", name.Data(), poisson ? "Poisson" : "Gaussian", e.value, e.error,
           v->getVal(), v->getError());
  }
  printf("-------------------------------------------------------------------------------------------\n");
  printf("%zu constrained parameters (pulls), %zu unconstrained (rateParams)\n", pulls.size(), rates.size());

  gStyle->SetOptStat(0);
  TCanvas *c = new TCanvas("c", "c", 1400, 900);
  c->SetBottomMargin(0.40); c->SetLeftMargin(0.09); c->SetRightMargin(0.02); c->SetTopMargin(0.10);

  // pulls: pre-fit +-1 and +-2 sigma bands, post-fit pull +- (post-fit / pre-fit uncertainty)
  int npages = (pulls.size() + perPage - 1) / perPage;
  for (int p = 0; p < npages; ++p) {
    size_t first = p * perPage, last = std::min(pulls.size(), first + perPage);
    double ymax = 3.0;
    for (size_t i = first; i < last; ++i) ymax = std::max(ymax, std::fabs(pulls[i].value) + pulls[i].error + 0.3);
    ymax = std::min(std::ceil(ymax), 6.0);
    TH1D *frame = makeFrame(pulls, first, last, TString::Format("frame_%d", p), -ymax, ymax, "(#theta - #theta_{0}) / #sigma_{0}");
    double xr = frame->GetNbinsX() - 0.5;
    TBox *band2 = new TBox(-0.5, -2, xr, 2), *band1 = new TBox(-0.5, -1, xr, 1);
    band2->SetFillColor(kGray); band2->SetLineColor(kGray);
    band1->SetFillColor(kGray + 1); band1->SetLineColor(kGray + 1);
    TGraphErrors *gG = new TGraphErrors(), *gP = new TGraphErrors();
    for (size_t i = first; i < last; ++i) {
      TGraphErrors *g = pulls[i].poisson ? gP : gG;
      int n = g->GetN();
      g->SetPoint(n, i - first, pulls[i].value);
      g->SetPointError(n, 0, pulls[i].error);
    }
    gG->SetMarkerStyle(20); gG->SetMarkerSize(1.0); gG->SetMarkerColor(kBlack); gG->SetLineColor(kRed); gG->SetLineWidth(2);
    gP->SetMarkerStyle(24); gP->SetMarkerSize(1.0); gP->SetMarkerColor(kAzure + 2); gP->SetLineColor(kAzure + 2); gP->SetLineWidth(2);
    frame->Draw("AXIS");
    band2->Draw();
    band1->Draw();
    TLine zero(-0.5, 0, xr, 0); zero.SetLineStyle(2); zero.Draw();
    if (gG->GetN()) gG->Draw("P SAME");
    if (gP->GetN()) gP->Draw("P SAME");
    frame->Draw("AXIS SAME");
    TLegend leg(0.40, 0.905, 0.80, 0.995);
    leg.SetNColumns(2); leg.SetBorderSize(0); leg.SetFillStyle(0); leg.SetTextSize(0.028);
    if (gG->GetN()) leg.AddEntry(gG, "nuisance", "lp");
    if (gP->GetN()) leg.AddEntry(gP, "MC stat. (Poisson): (#theta-n)/#sqrt{n}", "lp");
    leg.AddEntry(band1, "pre-fit #pm1#sigma", "f");
    leg.AddEntry(band2, "pre-fit #pm2#sigma", "f");
    leg.Draw();
    drawHeader(lumiText, TString::Format("CRonly fit: pulls (%d/%d)", p + 1, npages));
    savePage(c, outdir, TString::Format("pulls_%s_%d", postfix.Data(), p + 1));
  }

  // rateParams: post-fit value +- error, line at the nominal value
  int rpages = (rates.size() + perPage - 1) / perPage;
  for (int p = 0; p < rpages; ++p) {
    size_t first = p * perPage, last = std::min(rates.size(), first + perPage);
    double ymax = rateParamNominal * 2;
    for (size_t i = first; i < last; ++i) ymax = std::max(ymax, rates[i].value + rates[i].error);
    TH1D *frame = makeFrame(rates, first, last, TString::Format("rframe_%d", p), 0, ymax * 1.12, "post-fit value");
    TGraphErrors *g = new TGraphErrors();
    for (size_t i = first; i < last; ++i) { g->SetPoint(i - first, i - first, rates[i].value); g->SetPointError(i - first, 0, rates[i].error); }
    g->SetMarkerStyle(20); g->SetMarkerSize(1.0); g->SetLineWidth(2);
    frame->Draw("AXIS");
    TLine nom(-0.5, rateParamNominal, frame->GetNbinsX() - 0.5, rateParamNominal); nom.SetLineStyle(2); nom.SetLineColor(kRed + 1); nom.Draw();
    g->Draw("P SAME");
    drawHeader(lumiText, TString::Format("CRonly fit: unconstrained parameters (rateParams, nominal %g)%s", rateParamNominal,
                                         rpages > 1 ? TString::Format(" (%d/%d)", p + 1, rpages).Data() : ""));
    savePage(c, outdir, TString::Format("pulls_%s_rateParams_%d", postfix.Data(), p + 1));
  }
}
