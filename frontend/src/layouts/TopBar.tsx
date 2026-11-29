import { Box, AppBar, Button, IconButton, Toolbar, Typography } from '@mui/material'
import MenuIcon from '@mui/icons-material/Menu'

export type TopBarProps = {
  backendStatusLabel?: string
  /** Opens the navigation drawer on small screens (where the sidebar is hidden). */
  onMenuClick?: () => void
}

export default function TopBar({ backendStatusLabel = 'Backend status: unknown', onMenuClick }: TopBarProps) {
  return (
    <AppBar
      position="sticky"
      color="inherit"
      sx={{
        borderBottom: 1,
        borderColor: 'divider',
        bgcolor: 'background.paper',
      }}
    >
      <Toolbar sx={{ gap: 2, justifyContent: 'space-between' }}>
        <IconButton
          edge="start"
          color="inherit"
          aria-label="open navigation"
          onClick={onMenuClick}
          sx={{ display: { xs: 'inline-flex', md: 'none' } }}
        >
          <MenuIcon />
        </IconButton>
        <Box sx={{ minWidth: 0, flexGrow: 1 }}>
          <Typography variant="h6" fontWeight={700} noWrap>
            ArmorIQ Policy Admin
          </Typography>
          <Typography variant="body2" color="text.secondary" noWrap>
            Security controls, approvals, budgets, logs, and chat
          </Typography>
        </Box>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5 }}>
          <Box
            sx={{
              px: 1.5,
              py: 0.75,
              borderRadius: 999,
              bgcolor: 'success.50',
              color: 'success.dark',
              border: 1,
              borderColor: 'success.200',
              fontSize: 13,
              fontWeight: 600,
              whiteSpace: 'nowrap',
              display: { xs: 'none', sm: 'block' },
            }}
          >
            {backendStatusLabel}
          </Box>
          <Button variant="text" color="inherit" sx={{ display: { xs: 'none', sm: 'inline-flex' } }}>
            User menu
          </Button>
        </Box>
      </Toolbar>
    </AppBar>
  )
}
