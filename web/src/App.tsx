import { Navigate, Route, Routes } from "react-router";
import Layout from "./components/Layout";
import ClassicHome from "./pages/classic/Home";
import DraftHome from "./pages/draft/Home";
import WaiverWire from "./pages/draft/WaiverWire";
import TradeAnalyzer from "./pages/draft/TradeAnalyzer";
import DraftHelper from "./pages/draft/DraftHelper";
import DraftFixtures from "./pages/draft/Fixtures";
import ClassicFixtures from "./pages/classic/Fixtures";
import ClassicTransfers from "./pages/classic/Transfers";
import FreeHit from "./pages/classic/FreeHit";
import Wildcard from "./pages/classic/Wildcard";
import ChipStrategy from "./pages/classic/ChipStrategy";
import InitialSquad from "./pages/classic/InitialSquad";
import Fixtures from "./pages/fpl/Fixtures";
import PlayerStats from "./pages/fpl/PlayerStats";
import Lineups from "./pages/fpl/Lineups";
import Availability from "./pages/fpl/Availability";
import PriceChanges from "./pages/fpl/PriceChanges";
import GameweekReview from "./pages/fpl/GameweekReview";
import DraftTeamAnalysis from "./pages/draft/TeamAnalysis";
import ClassicTeamAnalysis from "./pages/classic/TeamAnalysis";
import DraftLeagueAnalysis from "./pages/draft/LeagueAnalysis";
import ClassicLeagueAnalysis from "./pages/classic/LeagueAnalysis";
import CommishMode from "./pages/draft/CommishMode";
import AlertSettings from "./pages/fpl/AlertSettings";
import LeagueSetup from "./pages/fpl/LeagueSetup";
import AppHome from "./pages/fpl/AppHome";
import Wrapped from "./pages/draft/Wrapped";
import ProjectionsHub from "./pages/projections/Hub";
import PlayerPage from "./pages/projections/Player";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/fpl" replace />} />
        <Route path="/classic" element={<ClassicHome />} />
        <Route path="/draft" element={<DraftHome />} />
        <Route path="/draft/waivers" element={<WaiverWire />} />
        <Route path="/draft/trades" element={<TradeAnalyzer />} />
        <Route path="/draft/helper" element={<DraftHelper />} />
        <Route path="/draft/fixtures" element={<DraftFixtures />} />
        <Route path="/classic/fixtures" element={<ClassicFixtures />} />
        <Route path="/classic/transfers" element={<ClassicTransfers />} />
        <Route path="/classic/free-hit" element={<FreeHit />} />
        <Route path="/classic/wildcard" element={<Wildcard />} />
        <Route path="/classic/chips" element={<ChipStrategy />} />
        <Route path="/classic/initial-squad" element={<InitialSquad />} />
        <Route path="/fpl/fixtures" element={<Fixtures />} />
        <Route path="/fpl/player-stats" element={<PlayerStats />} />
        <Route path="/fpl/lineups" element={<Lineups />} />
        <Route path="/fpl/availability" element={<Availability />} />
        <Route path="/fpl/prices" element={<PriceChanges />} />
        <Route path="/fpl/review" element={<GameweekReview />} />
        <Route path="/draft/team" element={<DraftTeamAnalysis />} />
        <Route path="/classic/team" element={<ClassicTeamAnalysis />} />
        <Route path="/draft/league" element={<DraftLeagueAnalysis />} />
        <Route path="/classic/league" element={<ClassicLeagueAnalysis />} />
        <Route path="/draft/commish" element={<CommishMode />} />
        <Route path="/fpl/alerts" element={<AlertSettings />} />
        <Route path="/fpl/setup" element={<LeagueSetup />} />
        <Route path="/fpl" element={<AppHome />} />
        <Route path="/draft/wrapped" element={<Wrapped />} />
        <Route path="/projections" element={<ProjectionsHub />} />
        <Route path="/projections/player/:code" element={<PlayerPage />} />
        <Route path="*" element={<Navigate to="/fpl" replace />} />
      </Route>
    </Routes>
  );
}
