/**
 * The console's frame — MASTER_PLAN §12.6, §12.9.
 *
 * **Organised by the question being asked, not by the module that answers it:**
 *
 *     Today           is everything all right, and what needs me
 *     Markets         what are prices doing
 *     Research        is there anything here worth trading
 *     Paper account   how is the simulated portfolio doing
 *     Live trading    place an order, see what the broker holds
 *     System          did the machinery run, and is it ready
 *     Guide           in what order does any of this get done
 *
 * Paper and live are separate places on purpose. Simulated and real rupees on
 * one screen is how one gets mistaken for the other.
 *
 * **The symbol and exchange belong to the frame**, so a chart, its analysis
 * and an order ticket are always about the same security.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import { AccountPanel, useAccount } from "./components/Account";
import type { AccountAction } from "./components/AccountMenu";
import { AccountSettings, type SettingsSection } from "./components/AccountSettings";
import { AuthPage } from "./components/AuthPage";
import { Detached, useDetached, WindowsMenu } from "./components/Detached";
import { Finder } from "./components/Finder";
import { Logo } from "./components/Logo";
import { PaperAccount } from "./components/PaperAccount";
import { ResearchDesk } from "./components/ResearchDesk";
import { Sidebar, WORKSPACES } from "./components/Sidebar";
import { SystemDesk } from "./components/SystemDesk";
import type { ContractTerms } from "./components/Ticket";
import { Today } from "./components/Today";
import { AccountStrip, Banners, TopBar } from "./components/TopBar";
import { TradeDesk } from "./components/TradeDesk";
import { Guide } from "./components/Guide";
import { Workspace as ChartWorkspace } from "./components/Workspace";
import {
  DEFAULT_LOCATION,
  readLocation,
  tabFor,
  writeLocation,
  type LiveTab,
  type Location,
  type PaperTab,
  type ResearchTab,
  type SystemTab,
  type Workspace,
} from "./location";
import type { Overview } from "./overview";
import { useTheme } from "./theme";
import { useApi } from "./useApi";
import { useVitals } from "./vitals";

//: Marks that the guide has been shown, so it opens once and is a reference
//: thereafter.
const SEEN_TUTORIAL = "neutron.tutorial.seen";

//: Marks that the operator chose to work without an account.
const SKIPPED_AUTH = "neutron.auth.skipped";

/** Storage that may refuse, as it does in some private windows. */
function remembered(key: string): boolean {
  try {
    return window.localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}

function remember(key: string): void {
  try {
    window.localStorage.setItem(key, "1");
  } catch {
    /* Losing the preference is harmless; failing to render is not. */
  }
}

/** Where to open: the address if there is one, the guide on a first visit. */
function opening(): Location {
  const there = readLocation();
  if (window.location.hash || remembered(SEEN_TUTORIAL)) return there;
  return { ...there, workspace: "guide" };
}

export function App() {
  const initial = useMemo(opening, []);
  const theme = useTheme();
  const { vitals, stop } = useVitals();
  const overview = useApi<Overview>("/overview", 60_000);

  const [workspace, setWorkspace] = useState<Workspace>(initial.workspace);
  //: Each workspace keeps its own tab, so leaving Research and coming back
  //: returns to the tab that was open.
  const [tabs, setTabs] = useState<Partial<Record<Workspace, string>>>({
    [initial.workspace]: initial.tab,
  });
  const [symbol, setSymbol] = useState(initial.symbol);
  const [venue, setVenue] = useState(initial.venue);
  const [contract, setContract] = useState<ContractTerms | null>(null);
  const tab = tabFor(workspace, tabs[workspace]);

  const detached = useDetached();

  const {
    status: accountStatus,
    resolved: accountResolved,
    refresh: refreshAccount,
    signOut,
  } = useAccount();
  const [accountView, setAccountView] = useState(initial.account);
  const [settingsSection, setSettingsSection] = useState(initial.section as SettingsSection);
  //: Once the operator has chosen to work without an account, the sign-in page
  //: does not come back by itself.
  const [skippedAuth, setSkippedAuth] = useState(() => remembered(SKIPPED_AUTH));
  //: Once the console has been shown it stays shown. The account database can
  //: answer late, and swapping a working screen for a sign-in page seconds
  //: after it opened reads as the app having crashed.
  const [opened, setOpened] = useState(false);

  const pickTab = useCallback((next: string) => {
    setTabs((current) => ({ ...current, [workspace]: next }));
  }, [workspace]);

  /** Follow a link such as "system/evening". */
  const go = useCallback((link: string) => {
    const there = readLocation(`#/${link}`);
    setWorkspace(there.workspace);
    if (there.tab) setTabs((current) => ({ ...current, [there.workspace]: there.tab }));
  }, []);

  const pickSymbol = useCallback((next: string) => {
    setSymbol(next);
    // A new name is not the old contract. Leaving it set would aim the ticket
    // at an option on a security you are no longer looking at.
    setContract(null);
  }, []);

  const study = useCallback(
    (picked: string) => {
      pickSymbol(picked);
      go("research/security");
    },
    [go, pickSymbol],
  );

  const trade = useCallback(
    (picked: string, terms: ContractTerms | null = null) => {
      setSymbol(picked);
      setContract(terms);
      go("live/desk");
    },
    [go],
  );

  useEffect(() => {
    if (workspace === "guide") remember(SEEN_TUTORIAL);
  }, [workspace]);

  // A digit per workspace. The mouse is optional (§12.8).
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      const on = event.target;
      if (on instanceof HTMLElement && on.closest("input, textarea, select")) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const match = WORKSPACES[Number(event.key) - 1];
      if (match) setWorkspace(match.id);
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, []);

  //: Keep the address in step with the console. `replaceState` rather than a
  //: hash assignment, so moving around does not fill the back button with a
  //: dozen entries nobody wants to walk through.
  useEffect(() => {
    const next = writeLocation({
      workspace,
      tab,
      symbol,
      venue,
      account: accountView,
      section: settingsSection,
    });
    if (next !== window.location.hash) window.history.replaceState(null, "", next);
  }, [workspace, tab, symbol, venue, accountView, settingsSection]);

  //: And the other direction, for a pasted link.
  useEffect(() => {
    const onHashChange = () => {
      const there = readLocation();
      setWorkspace(there.workspace);
      setTabs((current) => ({ ...current, [there.workspace]: there.tab }));
      setSymbol(there.symbol);
      setVenue(there.venue);
      setAccountView(there.account);
      setSettingsSection(there.section as SettingsSection);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  //: The preferred exchange arrives from the signed-in account. An address
  //: that names one is an instruction, and a saved default must not overrule
  //: the thing the operator just opened.
  useEffect(() => {
    if (initial.venue !== DEFAULT_LOCATION.venue) return;
    const preferred = accountStatus?.account?.settings.default_venue;
    if (preferred === "NSE" || preferred === "BSE") setVenue(preferred);
  }, [accountStatus, initial.venue]);

  const onAccountAction = useCallback(
    (action: AccountAction) => {
      if (action === "signout") {
        void signOut();
        return;
      }
      if (action === "signin") {
        setAccountView("auth");
        return;
      }
      setSettingsSection(
        action === "broker" ? "broker" : action === "preferences" ? "preferences" : "profile",
      );
      setAccountView("settings");
    },
    [signOut],
  );

  const waiting = !opened && !skippedAuth && !accountResolved && accountView !== "auth";
  const signInFirst =
    accountView === "auth" ||
    (!opened &&
      !skippedAuth &&
      accountStatus !== null &&
      accountStatus.accounts_available &&
      !accountStatus.signed_in);
  const showing = !waiting && !signInFirst && accountView === "none";
  useEffect(() => {
    if (showing) setOpened(true);
  }, [showing]);

  if (waiting) {
    return (
      <div className="authpage">
        <Logo size={38} title="Neutron" />
      </div>
    );
  }

  if (signInFirst) {
    return (
      <AuthPage
        userCount={accountStatus?.user_count ?? 0}
        apiTokenConfigured={accountStatus?.api_token_configured ?? false}
        accountsAvailable={accountStatus?.accounts_available ?? false}
        backend={accountStatus?.backend ?? "postgres"}
        onAuthenticated={() => {
          setAccountView("none");
          void refreshAccount();
        }}
        onSkip={() => {
          setSkippedAuth(true);
          remember(SKIPPED_AUTH);
          setAccountView("none");
        }}
      />
    );
  }

  if (accountView === "settings") {
    return (
      <AccountSettings
        account={accountStatus?.account ?? null}
        section={settingsSection}
        onSection={setSettingsSection}
        onClose={() => setAccountView("none")}
        onChanged={() => void refreshAccount()}
      />
    );
  }

  const notices = overview.data?.notices ?? [];
  const attention = {
    count: notices.filter((notice) => notice.level !== "decide").length,
    urgent: notices.some((notice) => notice.level === "urgent"),
  };

  return (
    <div className="shell">
      <Sidebar active={workspace} onPick={setWorkspace} vitals={vitals} attention={attention}>
        <AccountPanel status={accountStatus} onAction={onAccountAction} />
      </Sidebar>

      <div className="shell-main">
        <Banners
          vitals={vitals}
          onStop={stop}
          onShowLimits={() => go("system/limits")}
        />
        <TopBar
          title={WORKSPACES.find((entry) => entry.id === workspace)?.label ?? ""}
          vitals={vitals}
          theme={theme}
          onStop={stop}
          finder={
            <Finder
              symbol={symbol}
              venue={venue}
              onVenue={setVenue}
              onSymbol={(picked) => {
                // On a page with no security of its own, choosing one is a
                // request to look at it, not a setting for later.
                if (workspace === "research" && tab !== "crosssection" && tab !== "security")
                  study(picked);
                else if (workspace === "research" || workspace === "live") pickSymbol(picked);
                else study(picked);
              }}
            />
          }
          windows={<WindowsMenu state={detached} symbol={symbol} venue={venue} />}
        />
        <AccountStrip vitals={vitals} />

        <main className="stage">
          {workspace === "today" && <Today overview={overview} onGo={go} onSecurity={study} />}

          {workspace === "markets" && <ChartWorkspace onTrade={trade} />}

          {workspace === "research" && (
            <ResearchDesk
              tab={tab as ResearchTab}
              onTab={pickTab}
              symbol={symbol}
              venue={venue}
              onSymbol={pickSymbol}
              onTrade={trade}
              onTradeContract={trade}
            />
          )}

          {workspace === "paper" && (
            <PaperAccount tab={tab as PaperTab} onTab={pickTab} onSecurity={study} />
          )}

          {workspace === "live" && (
            <TradeDesk
              tab={tab as LiveTab}
              onTab={pickTab}
              symbol={symbol}
              onSymbolChange={pickSymbol}
              contract={contract}
              onContractChange={setContract}
            />
          )}

          {workspace === "system" && (
            <SystemDesk tab={tab as SystemTab} onTab={pickTab} vitals={vitals} />
          )}

          {workspace === "guide" && <Guide />}
        </main>
      </div>

      <Detached state={detached} />
    </div>
  );
}
