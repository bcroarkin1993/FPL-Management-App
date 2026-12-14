/** Each club's primary and text colour, keyed on FPL's `short_name`. Used
 *  for the player page's header band; an unknown club falls back to the
 *  panel colour, never to another club's. */
export const CLUB_COLOURS: Record<string, { bg: string; fg: string; name: string }> = {
  ARS: { bg: "#db0007", fg: "#ffffff", name: "Arsenal" },
  AVL: { bg: "#670e36", fg: "#95bfe5", name: "Aston Villa" },
  BOU: { bg: "#da291c", fg: "#000000", name: "Bournemouth" },
  BRE: { bg: "#e30613", fg: "#ffffff", name: "Brentford" },
  BHA: { bg: "#0057b8", fg: "#ffffff", name: "Brighton" },
  CHE: { bg: "#034694", fg: "#ffffff", name: "Chelsea" },
  COV: { bg: "#59cbe8", fg: "#0b2340", name: "Coventry City" },
  CRY: { bg: "#1b458f", fg: "#c4122e", name: "Crystal Palace" },
  EVE: { bg: "#003399", fg: "#ffffff", name: "Everton" },
  FUL: { bg: "#f5f5f5", fg: "#000000", name: "Fulham" },
  HUL: { bg: "#f5a12d", fg: "#000000", name: "Hull City" },
  IPS: { bg: "#0044a9", fg: "#ffffff", name: "Ipswich Town" },
  LEE: { bg: "#ffffff", fg: "#1d428a", name: "Leeds" },
  LIV: { bg: "#c8102e", fg: "#ffffff", name: "Liverpool" },
  MCI: { bg: "#6cabdd", fg: "#0b2340", name: "Man City" },
  MUN: { bg: "#da291c", fg: "#fbe122", name: "Man Utd" },
  NEW: { bg: "#241f20", fg: "#ffffff", name: "Newcastle" },
  NFO: { bg: "#dd0000", fg: "#ffffff", name: "Nott'm Forest" },
  TOT: { bg: "#132257", fg: "#ffffff", name: "Spurs" },
  SUN: { bg: "#eb172b", fg: "#ffffff", name: "Sunderland" },
};

export const POS_NAMES: Record<string, string> = { G: "Goalkeeper", D: "Defender", M: "Midfielder", F: "Forward" };
