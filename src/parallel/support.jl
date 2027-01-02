# What runs on several ranks. Everything else is refused by `check_ranks`.

supports_ranks(::Union{DispersivePoles,Periodic,BlochPeriodic,CPML,SphericalPML,MurBoundary,PointDipole,PlaneWavePulse,HuygensSurfaceSource,ModeSource}) = true
supports_ranks(::Union{VoigtGyrotropy,FourTemperatureLLB,DynamicLLG,InverseFaradayTorque}) = true
supports_ranks(::Union{EnergyLedger,FluxSpectrum,FieldTrace,FieldSpectrum,NearToFarMonitor,SParameterMonitor,MagnetTrace,MagnetSnapshot}) = true

ranks_of(ws::YeeWorkspace) = ranks_of(ws.grid)
ranks_of(ws::DGWorkspace) = ranks_of(ws.mesh)
