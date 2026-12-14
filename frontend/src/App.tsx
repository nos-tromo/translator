import { QueryClientProvider, useQuery } from '@tanstack/react-query'
import { AppShell, PageHeader } from '@infra/ui'
import { purposeRequired } from './api/config'
import { getVersion, getWhoami } from './api/translator'
import { queryClient } from './api/queryClient'
import { AppPurposeBar } from './components/AppPurposeBar'
import { TranslatePanel } from './components/TranslatePanel'
import { useAppConfig } from './hooks/useAppConfig'
import { AppHelp } from './help/AppHelp'
import { LanguageProvider, useT } from './i18n/LanguageContext'

function AppContent() {
  const t = useT()
  // Already loaded: LanguageProvider waits for the same query.
  const { data: config } = useAppConfig()
  const { data } = useQuery({
    queryKey: ['version'],
    queryFn: getVersion,
    staleTime: Infinity,
  })
  // Loading and error states both resolve to `undefined` so the shell
  // omits the user menu when whoami is unresolved; auth is still verified
  // by the trusted X-Auth-User header from the edge gateway upstream.
  const { data: whoami } = useQuery({
    queryKey: ['whoami'],
    queryFn: getWhoami,
    staleTime: Infinity,
    gcTime: Infinity,
    retry: false,
  })
  return (
    <AppShell
      title="Translator"
      version={data?.version ? `v${data.version}` : undefined}
      user={whoami?.display_name ?? whoami?.username ?? undefined}
      homeLabel={t('appheader.home')}
      themeLabels={{
        system: t('appheader.theme_system'),
        light: t('appheader.theme_light'),
        dark: t('appheader.theme_dark'),
      }}
      signOutLabel={t('appheader.sign_out')}
      headerActions={<AppPurposeBar required={purposeRequired(config)} />}
      help={<AppHelp />}
    >
      <div className="flex min-h-full flex-col p-8">
        <PageHeader title={t('page.title')} caption={t('page.caption')} />
        <TranslatePanel />
      </div>
    </AppShell>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <LanguageProvider>
        <AppContent />
      </LanguageProvider>
    </QueryClientProvider>
  )
}
